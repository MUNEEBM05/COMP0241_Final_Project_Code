"""View point clouds and cut out an axis-aligned box (cube/cuboid) of them.

    python lidar_utils_box_ja.py CLOUD                                   view the cloud
    python lidar_utils_box_ja.py CLOUD x0 x1 y0 y1 z0 z1                 view it with the box drawn on
    python lidar_utils_box_ja.py CLOUD x0 x1 y0 y1 z0 z1 OUT.pcd         ...and save the points inside the box
    add "crop" to view only the points inside the box, "nogui" to skip the viewer

CLOUD can be .pcd / .ply / .xyz / .pts (Open3D), .las (uncompressed), or Livox .lvx / .lvx2.
LVX files hold many frames (usually 50 ms each), all accumulated by default; "frames=0:20" keeps frames 0-19.
LVX points are converted from mm to metres; LAS points are in the file's own units.
LAS and LVX points are coloured by intensity / reflectivity (blue low -> red high).

Box coordinates are in the cloud's own units (usually metres); the order within each pair doesn't matter.
In the viewer: left-drag rotates, right-drag / ctrl-drag pans, scroll zooms, R resets the view, Q closes.
Inside the box points are drawn red, outside grey; the axes are X red, Y green, Z blue.
"""
import struct
import sys
from pathlib import Path

import numpy as np
import open3d as o3d


# --------------------------------------------------------------------------------------------- readers
def _cloud(xyz, intensity=None):
    """Open3D cloud from (N, 3) points, coloured by intensity (turbo colour map) if given."""
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64)))
    if intensity is not None and len(intensity):
        import matplotlib
        i = np.asarray(intensity, dtype=np.float64)
        hi = np.percentile(i, 99) or 1.0
        pcd.colors = o3d.utility.Vector3dVector(matplotlib.colormaps["turbo"](np.clip(i / hi, 0, 1))[:, :3])
    return pcd


def read_las(path):
    """Uncompressed .las (versions 1.0-1.4, any point format). Returns (xyz in file units, intensity).
    Every point format starts with X, Y, Z (int32) and intensity (uint16); xyz = int * scale + offset."""
    with open(path, "rb") as fh:
        head = fh.read(375)
        if head[:4] != b"LASF":
            raise ValueError(f"{path} is not a LAS file")
        major, minor = head[24], head[25]
        data_offset, = struct.unpack_from("<I", head, 96)
        rec_len, = struct.unpack_from("<H", head, 105)
        count, = struct.unpack_from("<I", head, 107)
        if count == 0 and (major, minor) >= (1, 4):
            count, = struct.unpack_from("<Q", head, 247)     # LAS 1.4 keeps large counts here
        scale = np.array(struct.unpack_from("<3d", head, 131))
        offset = np.array(struct.unpack_from("<3d", head, 155))
        fh.seek(data_offset)
        raw = fh.read(count * rec_len)
    dt = np.dtype({"names": ["X", "Y", "Z", "I"], "formats": ["<i4", "<i4", "<i4", "<u2"],
                   "offsets": [0, 4, 8, 12], "itemsize": rec_len})
    rec = np.frombuffer(raw, dtype=dt, count=len(raw) // rec_len)
    raw_xyz = np.column_stack([rec["X"], rec["Y"], rec["Z"]])
    keep = np.any(raw_xyz != 0, axis=1)     # (0, 0, 0) = no return (e.g. Livox data exported to LAS)
    xyz = raw_xyz[keep] * scale + offset
    print(f"  LAS {major}.{minor}, point format {head[104]}, scale {scale.tolist()}, "
          f"{np.count_nonzero(~keep)} no-return (0, 0, 0) points dropped")
    return xyz, rec["I"][keep].astype(np.float64)


# Livox LVX (v1) point data types: (numpy dtype of one point, cartesian?)
_LVX1_TYPES = {
    0: (np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1")]), True),
    1: (np.dtype([("d", "<u4"), ("th", "<u2"), ("ph", "<u2"), ("r", "u1")]), False),
    2: (np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("tag", "u1")]), True),
    3: (np.dtype([("d", "<u4"), ("th", "<u2"), ("ph", "<u2"), ("r", "u1"), ("tag", "u1")]), False),
    4: (np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("tag", "u1"),
                  ("x2", "<i4"), ("y2", "<i4"), ("z2", "<i4"), ("r2", "u1"), ("tag2", "u1")]), True),
    5: (np.dtype([("th", "<u2"), ("ph", "<u2"), ("d", "<u4"), ("r", "u1"), ("tag", "u1"),
                  ("d2", "<u4"), ("r2", "u1"), ("tag2", "u1")]), False),
}
_LVX1_PER_PACKAGE = {0: 100, 1: 100, 2: 96, 3: 96, 4: 48, 5: 48, 6: 1}
_LVX1_IMU_BYTES = 24
# Livox LVX2 point data types (HAP, Mid-360): cartesian mm (int32) or cm (int16)
_LVX2_TYPES = {
    1: (np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("r", "u1"), ("tag", "u1")]), 1.0),
    2: (np.dtype([("x", "<i2"), ("y", "<i2"), ("z", "<i2"), ("r", "u1"), ("tag", "u1")]), 10.0),
}


def _rpy_matrix(roll, pitch, yaw):
    """Rotation from roll, pitch, yaw in degrees (Rz(yaw) Ry(pitch) Rx(roll))."""
    r, p, y = np.radians([roll, pitch, yaw])
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _lvx1_points(dtype_id, buf):
    """Cartesian points (mm) and reflectivity from one LVX v1 package's point data."""
    dt, cart = _LVX1_TYPES[dtype_id]
    p = np.frombuffer(buf, dtype=dt)
    if cart:
        xyz = [np.column_stack([p["x"], p["y"], p["z"]])]
        refl = [p["r"]]
        if "x2" in dt.names:
            xyz.append(np.column_stack([p["x2"], p["y2"], p["z2"]])); refl.append(p["r2"])
    else:   # spherical: depth (mm), theta = zenith angle, phi = azimuth, both in 0.01 deg
        th, ph = np.radians(p["th"] / 100.0), np.radians(p["ph"] / 100.0)
        unit = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
        xyz = [unit * p["d"][:, None]]
        refl = [p["r"]]
        if "d2" in dt.names:
            xyz.append(unit * p["d2"][:, None]); refl.append(p["r2"])
    return np.vstack(xyz).astype(np.float64), np.concatenate(refl).astype(np.float64)


def read_lvx(path, frames=None):
    """Livox .lvx (v1, Livox Viewer 1: Mid/Horizon/Tele/Avia) or .lvx2 (Livox Viewer 2: HAP/Mid-360).
    All frames are accumulated (Livox scans are non-repetitive, so more frames = denser cloud); frames=(a, b)
    keeps only frames a..b-1 (one frame is usually 50 ms). Points are returned in metres, with each device's
    extrinsics applied if they were enabled when recording; no-return points (0, 0, 0) are dropped.
    Returns (xyz in m, reflectivity)."""
    data = Path(path).read_bytes()
    if data[:10] != b"livox_tech":
        raise ValueError(f"{path} is not a Livox LVX file")
    version = data[16]
    frame_ms, n_dev = struct.unpack_from("<IB", data, 24)
    pos = 29
    devices = []
    for _ in range(n_dev):
        if version == 1:      # 59 bytes: SN 16, hub SN 16, index u8, type u8, extrinsic enable u8, 6 floats
            dev_id, dev_type, enable = data[pos + 32], data[pos + 33], data[pos + 34]
            rpyxyz = struct.unpack_from("<6f", data, pos + 35)
            t_scale, pos = 1000.0, pos + 59       # translation stored in m, points in mm
        else:                 # 63 bytes: SN 16, hub SN 16, lidar id u32, reserved u8, type u8, enable u8, 6 floats
            dev_id, = struct.unpack_from("<I", data, pos + 32)
            dev_type, enable = data[pos + 37], data[pos + 38]
            rpyxyz = struct.unpack_from("<6f", data, pos + 39)
            t_scale, pos = 1.0, pos + 63          # translation stored in mm
        sn = data[pos - (59 if version == 1 else 63):][:16].split(b"\0")[0].decode(errors="replace")
        devices.append(dict(id=dev_id, enable=enable, R=_rpy_matrix(*rpyxyz[:3]),
                            t=np.array(rpyxyz[3:]) * t_scale))
        print(f"  device {dev_id}: SN {sn}, type {dev_type}, extrinsic "
              + (f"roll/pitch/yaw {rpyxyz[0]:.2f}/{rpyxyz[1]:.2f}/{rpyxyz[2]:.2f} deg, "
                 f"xyz {rpyxyz[3]:.3f}/{rpyxyz[4]:.3f}/{rpyxyz[5]:.3f}" if enable else "off"))
    by_id = {d["id"]: d for d in devices}

    chunks, refls = {}, {}
    frame = 0
    while pos + 24 <= len(data):
        cur, nxt, _idx = struct.unpack_from("<QQQ", data, pos)
        if nxt <= cur or nxt > len(data):        # last frame: next offset may be 0 or past the end
            nxt = len(data)
        if frames is None or frames[0] <= frame < frames[1]:
            p = pos + 24
            while p < nxt:
                if version == 1:
                    dev_id, dtype_id = data[p], data[p + 10]
                    p += 19
                    if dtype_id == 6:
                        p += _LVX1_IMU_BYTES
                        continue
                    if dtype_id not in _LVX1_TYPES:
                        raise ValueError(f"unknown LVX data type {dtype_id} at byte {p - 19}")
                    size = _LVX1_PER_PACKAGE[dtype_id] * _LVX1_TYPES[dtype_id][0].itemsize
                    xyz, refl = _lvx1_points(dtype_id, data[p:p + size])
                else:
                    dev_id, = struct.unpack_from("<I", data, p + 1)
                    dtype_id = data[p + 17]
                    size, = struct.unpack_from("<I", data, p + 18)
                    p += 27
                    if dtype_id in _LVX2_TYPES:
                        dt, to_mm = _LVX2_TYPES[dtype_id]
                        pts = np.frombuffer(data[p:p + size], dtype=dt, count=size // dt.itemsize)
                        xyz = np.column_stack([pts["x"], pts["y"], pts["z"]]).astype(np.float64) * to_mm
                        refl = pts["r"].astype(np.float64)
                    else:       # IMU or unknown: skip by its length
                        p += size
                        continue
                p += size
                chunks.setdefault(dev_id, []).append(xyz)
                refls.setdefault(dev_id, []).append(refl)
        frame += 1
        pos = nxt

    all_xyz, all_refl = [], []
    for dev_id, parts in chunks.items():
        xyz, refl = np.vstack(parts), np.concatenate(refls[dev_id])
        keep = np.any(xyz != 0, axis=1)
        xyz, refl = xyz[keep], refl[keep]
        d = by_id.get(dev_id)
        if d is not None and d["enable"]:
            xyz = xyz @ d["R"].T + d["t"]
        all_xyz.append(xyz / 1000.0)
        all_refl.append(refl)
    if not all_xyz:
        raise ValueError(f"No points in {path}")
    shown = f"{frames[0]}..{min(frames[1], frame) - 1}" if frames else f"all {frame}"
    print(f"  LVX v{version}, {frame} frames of {frame_ms} ms, using {shown}")
    return np.vstack(all_xyz), np.concatenate(all_refl)


def load_pcd(path, frames=None):
    """Read a point cloud (.pcd, .ply, .xyz, .pts, ... via Open3D; .las; .lvx / .lvx2) and print its size and
    extent (useful for choosing box coordinates). frames=(a, b) selects LVX frames a..b-1."""
    ext = Path(path).suffix.lower()
    if ext == ".laz":
        raise ValueError("Compressed .laz isn't supported: pip install laspy[lazrs] and convert it to .las")
    if ext == ".las":
        pcd = _cloud(*read_las(path))
    elif ext in (".lvx", ".lvx2"):
        pcd = _cloud(*read_lvx(path, frames))
    else:
        pcd = o3d.io.read_point_cloud(str(path))
    if pcd.is_empty():
        raise ValueError(f"No points read from {path}")
    lo, hi = pcd.get_min_bound(), pcd.get_max_bound()
    print(f"{path}: {len(pcd.points)} points")
    for name, a, b in zip("xyz", lo, hi):
        print(f"  {name}: {a:10.3f} .. {b:10.3f}")
    return pcd


def lowest_x_point(pcd):
    """The point with the smallest x coordinate. Prints it and returns (index, [x, y, z])."""
    pts = np.asarray(pcd.points)
    i = int(np.argmin(pts[:, 0]))
    print(f"lowest x: point {i} at x = {pts[i, 0]:.3f}, y = {pts[i, 1]:.3f}, z = {pts[i, 2]:.3f}")
    return i, pts[i]


def make_box(x, y, z):
    """Axis-aligned box from three (min, max) pairs, in either order."""
    lo = [min(x), min(y), min(z)]
    hi = [max(x), max(y), max(z)]
    return o3d.geometry.AxisAlignedBoundingBox(np.array(lo, float), np.array(hi, float))


def crop_pcd(pcd, x, y, z):
    """Points of pcd inside the box x=(x0, x1), y=(y0, y1), z=(z0, z1), as a new cloud."""
    box = make_box(x, y, z)
    inside = pcd.crop(box)
    print(f"box x {box.min_bound[0]:.3f}..{box.max_bound[0]:.3f}, y {box.min_bound[1]:.3f}..{box.max_bound[1]:.3f}, "
          f"z {box.min_bound[2]:.3f}..{box.max_bound[2]:.3f}: {len(inside.points)} of {len(pcd.points)} points inside")
    return inside


def save_crop(pcd, x, y, z, out_path):
    """Save the points of pcd inside the box to out_path (.pcd, .ply, ...). Returns the cropped cloud."""
    inside = crop_pcd(pcd, x, y, z)
    if inside.is_empty():
        print("  nothing inside the box - not saved")
        return inside
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_point_cloud(str(out_path), inside):
        raise IOError(f"Could not write {out_path}")
    print(f"  saved {out_path}")
    return inside


def view_pcd(pcd, x=None, y=None, z=None, crop_only=False, title="point cloud"):
    """Open an interactive viewer. If a box is given it is drawn as a wireframe, points inside are red and
    outside grey; crop_only=True shows only the points inside."""
    geoms = []
    size = float(np.max(pcd.get_max_bound() - pcd.get_min_bound()))
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1 * size))

    if x is None:
        geoms.append(pcd)
    else:
        box = make_box(x, y, z)
        idx = box.get_point_indices_within_bounding_box(pcd.points)
        shown = o3d.geometry.PointCloud(pcd)            # copy: don't change the caller's colours
        colours = np.full((len(shown.points), 3), 0.6)
        colours[idx] = [1.0, 0.0, 0.0]
        shown.colors = o3d.utility.Vector3dVector(colours)
        if crop_only:
            shown = shown.select_by_index(idx)
        lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(box)
        lines.paint_uniform_color([0.0, 0.4, 1.0])
        geoms += [shown, lines]

    o3d.visualization.draw_geometries(geoms, window_name=title, width=1280, height=800)


def main(argv):
    flags = {a.lower() for a in argv if a.lower() in ("crop", "nogui")}
    frames = None
    for a in argv:
        if a.lower().startswith("frames="):
            lo, hi = a.split("=", 1)[1].split(":")
            frames = (int(lo or 0), int(hi) if hi else 10 ** 9)
    args = [a for a in argv if a.lower() not in flags and not a.lower().startswith("frames=")]
    files = [a for a in args if not _is_number(a)]
    nums = [float(a) for a in args if _is_number(a)]
    if not files or len(nums) not in (0, 6):
        sys.exit(__doc__)

    pcd = load_pcd(files[0], frames)
    lowest_x_point(pcd)
    box = (nums[0:2], nums[2:4], nums[4:6]) if nums else (None, None, None)
    if nums and len(files) > 1:
        save_crop(pcd, *box, files[1])
    elif nums:
        crop_pcd(pcd, *box)
    if "nogui" not in flags:
        view_pcd(pcd, *box, crop_only="crop" in flags, title=Path(files[0]).name)


def _is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main(sys.argv[1:])
