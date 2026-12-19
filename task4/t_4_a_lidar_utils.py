"""LiDAR point cloud utilities for task 4a.

    python t_4_a_lidar_utils.py CLOUD.pcd [num_slices=6] [slice_width=0.01] [nogui]

slice_through_centre(pcd_set, num_slices, slice_width)
    The centre is the point with the smallest x (the point nearest the LiDAR, whose x axis points out
    from the sensor). Every slice is a thin slab of points around a plane that
    - goes through the centre, and
    - contains the x direction (the plane is parallel to the x axis).
    The planes are the x axis line through the centre rotated about itself in even steps of
    180 / num_slices degrees (a plane at angle a and at a + 180 is the same plane, so 0 - 180 covers all).
    At angle a the plane holds x and the in-plane direction u = (0, cos a, sin a); its normal is
    n = (0, -sin a, cos a). A point p is in the slice when |(p - centre) . n| <= slice_width / 2.

slice_through_plane(pcd_set, normal, num_slices, slice_width, out_path)
    num_slices parallel slices of thickness slice_width, all parallel to the plane with the given normal,
    evenly spaced from the furthest point below the plane (slice 0) to the furthest point above (last slice).
"""
import os
import re
import sys

import numpy as np
import open3d as o3d


def _as_points(pcd_set):
    """(N, 3) float array from an Open3D point cloud or an array."""
    if isinstance(pcd_set, o3d.geometry.PointCloud):
        return np.asarray(pcd_set.points, dtype=float)
    pts = np.asarray(pcd_set, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"expected an Open3D PointCloud or an (N, 3) array, got shape {pts.shape}")
    return pts


def find_centre(pcd_set):
    """Centre = the point with the smallest x. Returns (centre (3,), its index)."""
    pts = _as_points(pcd_set)
    if len(pts) == 0:
        raise ValueError("the point cloud is empty")
    i = int(np.argmin(pts[:, 0]))
    return pts[i].copy(), i


def slice_out_path(out_path, k):
    """File name for slice k (the for loop step): out_path's name with _k added before .pcd.
    out_path can be a .pcd path (slices/ball.pcd -> slices/ball_0.pcd, ball_1.pcd, ...) or a folder
    (slices -> slices/slice_0.pcd, slice_1.pcd, ...)."""
    if out_path.lower().endswith(".pcd"):
        return f"{out_path[:-4]}_{k}.pcd"
    return os.path.join(out_path, f"slice_{k}.pcd")


def slice_through_centre(pcd_set, num_slices, slice_width, out_path=None):
    """Slices of the cloud through its centre (the smallest-x point), in planes parallel to the x axis,
    at num_slices evenly spaced angles from 0 up to (not including) 180 degrees.

    pcd_set     : Open3D PointCloud (or (N, 3) array) - the points to slice
    num_slices  : number of slices (planes), >= 1
    slice_width : total thickness of each slice, in the cloud's units (metres for our clouds)
    out_path    : optional. If given, each slice is saved as its own .pcd, the name ending with the for
                  loop step number k (see slice_out_path): ball.pcd -> ball_0.pcd, ball_1.pcd, ...
                  A slice with no points is not saved.

    Returns (centre, slices). slices is a list, one dict per plane:
        angle_deg - rotation of the plane about the x axis line through the centre (0 = the x-y plane)
        normal    - unit normal of the plane, (0, -sin a, cos a)
        direction - in-plane unit direction across x, (0, cos a, sin a)
        indices   - indices of the points in the slice (into pcd_set)
        points    - (M, 3) those points
        uv        - (M, 2) the points in the plane's own 2-D coordinates, relative to the centre:
                    u = along x, v = along `direction` (ready for a 2-D curve or circle fit)
        pcd       - the slice as an Open3D PointCloud (keeps colours/normals if pcd_set had them)
        path      - the file it was saved to (None if out_path was not given or the slice is empty)
    """
    num_slices = int(num_slices)
    if num_slices < 1:
        raise ValueError("num_slices must be at least 1")
    if slice_width <= 0:
        raise ValueError("slice_width must be > 0")

    pts = _as_points(pcd_set)
    centre, _ = find_centre(pts)
    rel = pts - centre
    x_hat = np.array([1.0, 0.0, 0.0])
    half = slice_width / 2.0

    slices = []
    for k in range(num_slices):
        a = np.pi * k / num_slices
        direction = np.array([0.0, np.cos(a), np.sin(a)])
        normal = np.array([0.0, -np.sin(a), np.cos(a)])
        idx = np.flatnonzero(np.abs(rel @ normal) <= half)
        if isinstance(pcd_set, o3d.geometry.PointCloud):
            sub = pcd_set.select_by_index(idx.tolist())
        else:
            sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[idx]))
        path = None
        if out_path is not None:
            if len(idx) == 0:
                print(f"  slice {k} (angle {np.degrees(a):.1f} deg): no points - not saved")
            else:
                path = slice_out_path(out_path, k)
                os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
                o3d.io.write_point_cloud(path, sub)
                print(f"  slice {k} (angle {np.degrees(a):.1f} deg, {len(idx)} points) saved {path}")
        slices.append(dict(angle_deg=float(np.degrees(a)), normal=normal, direction=direction,
                           indices=idx, points=pts[idx],
                           uv=np.column_stack([rel[idx] @ x_hat, rel[idx] @ direction]),
                           pcd=sub, path=path))
    return centre, slices


def slice_through_plane(pcd_set, normal, num_slices, slice_width=None, out_path=None, plane_point=None):
    """Cut num_slices parallel slices of thickness slice_width from the cloud, all parallel to the plane with
    the given normal.

    Each point's signed distance from the plane is s = (p - plane_point) . n_hat (n_hat = normal made unit
    length): negative = below the plane, positive = above. The slices are evenly spaced from the furthest
    point below the plane (smallest s) to the furthest point above (largest s): slice 0 starts at the
    furthest point below and the last slice ends at the furthest point above. Slice k holds the points with
        s_from <= s < s_to   (the last slice also takes s = s_to),   s_to - s_from = slice_width.
    With slice_width = None the thickness is (max s - min s) / num_slices: the slices touch, with no gaps
    or overlaps, so every point is in exactly one slice. A smaller width leaves gaps between the slices;
    a larger one makes neighbouring slices overlap.

    pcd_set     : Open3D PointCloud (or (N, 3) array)
    normal      : plane normal (3,), any length; it sets which side is "above"
    num_slices  : number of slices, >= 1
    slice_width : thickness of each slice in the cloud's units (m), or None (see above)
    out_path    : optional. Each slice is saved as its own .pcd, the name ending with the loop counter k
                  (ball.pcd -> ball_0.pcd, ball_1.pcd, ...; see slice_out_path). Empty slices are not saved.
    plane_point : optional point on the plane (default: the origin, i.e. the sensor). It only shifts the
                  reported distances, not which points end up together.

    Returns a list, one dict per slice (k = 0 is the furthest below):
        k, s_from, s_to - the slice's range of signed distance from the plane (cloud units)
        indices, points, pcd, path - as in slice_through_centre
    """
    num_slices = int(num_slices)
    if num_slices < 1:
        raise ValueError("num_slices must be at least 1")
    if slice_width is not None and slice_width <= 0:
        raise ValueError("slice_width must be > 0")
    n = np.asarray(normal, dtype=float).reshape(3)
    if np.linalg.norm(n) < 1e-12:
        raise ValueError("the plane normal must not be zero")
    n = n / np.linalg.norm(n)
    p0 = np.zeros(3) if plane_point is None else np.asarray(plane_point, dtype=float).reshape(3)

    pts = _as_points(pcd_set)
    if len(pts) == 0:
        raise ValueError("the point cloud is empty")
    s = (pts - p0) @ n
    s_min, s_max = float(s.min()), float(s.max())
    span = s_max - s_min
    w = span / num_slices if slice_width is None else float(slice_width)

    # slice centres, evenly spaced so slice 0 starts at s_min and the last slice ends at s_max
    if num_slices == 1:
        centres = np.array([(s_min + s_max) / 2])
    else:
        centres = np.linspace(s_min + w / 2, s_max - w / 2, num_slices)
    s_from, s_to = centres - w / 2, centres + w / 2
    if num_slices > 1:
        s_from[0], s_to[-1] = s_min, s_max          # exact ends (no rounding loss at the extreme points)
    step = (centres[1] - centres[0]) if num_slices > 1 else 0.0

    print(f"plane normal [{n[0]:.4f}, {n[1]:.4f}, {n[2]:.4f}] through [{p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f}]: "
          f"distances {s_min:.4f} (furthest below) .. {s_max:.4f} (furthest above)")
    print(f"  {num_slices} slices of width {w:.4f}" + (f", every {step:.4f}" if num_slices > 1 else "")
          + (" (touching)" if slice_width is None else
             " (overlapping)" if num_slices > 1 and w > step + 1e-12 else
             " (with gaps)" if num_slices > 1 and w < step - 1e-12 else ""))
    if w > span and num_slices > 1:
        print("  note: slice_width is larger than the whole cloud - every slice holds every point")

    slices = []
    for k in range(num_slices):
        last = k == num_slices - 1
        inside = (s >= s_from[k]) & ((s <= s_to[k]) if last else (s < s_to[k]))
        idx = np.flatnonzero(inside)
        if isinstance(pcd_set, o3d.geometry.PointCloud):
            sub = pcd_set.select_by_index(idx.tolist())
        else:
            sub = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[idx]))
        path = None
        if out_path is not None and len(idx):
            path = slice_out_path(out_path, k)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            o3d.io.write_point_cloud(path, sub)
        print(f"  slice {k}: {s_from[k]:8.4f} .. {s_to[k]:8.4f}   {len(idx):7d} points"
              + (f"   saved {path}" if path else ("   (empty - not saved)" if out_path and not len(idx) else "")))
        slices.append(dict(k=k, s_from=float(s_from[k]), s_to=float(s_to[k]),
                           indices=idx, points=pts[idx], pcd=sub, path=path))
    return slices


def _fit_circle_2d(uv):
    """Least-squares circle through 2-D points. Returns (cu, cv, r, rms).
    Algebraic (Kasa) fit first: u^2 + v^2 + D u + E v + F = 0 is linear in D, E, F. Then refined by
    minimising the geometric distance of every point to the circle, |p - c| - r."""
    from scipy.optimize import least_squares
    u, v = uv[:, 0], uv[:, 1]
    A = np.column_stack([u, v, np.ones_like(u)])
    D, E, F = np.linalg.lstsq(A, -(u ** 2 + v ** 2), rcond=None)[0]
    c0 = np.array([-D / 2, -E / 2])
    r0 = np.sqrt(max(c0 @ c0 - F, 1e-12))
    res = least_squares(lambda q: np.hypot(u - q[0], v - q[1]) - q[2], [c0[0], c0[1], r0])
    cu, cv, r = res.x
    r = abs(r)
    rms = float(np.sqrt(np.mean((np.hypot(u - cu, v - cv) - r) ** 2)))
    return float(cu), float(cv), float(r), rms


def fit_circle_to_cloud(centre, slices, min_points=10, n_circle=180):
    """Best-fit circle for every slice from slice_through_centre (pass its two outputs: centre, slices).

    Each slice is flat: its points lie in a plane through `centre` spanned by x and the slice's `direction`,
    so the circle is fitted in 2-D to the slice's (u, v) coordinates (u along x, v along direction) and then
    put back in 3-D:  C = centre + cu * x + cv * direction,  circle(t) = C + r (cos t * x + sin t * direction).
    Slices with fewer than min_points points are skipped (circle None).

    Returns a list, one dict per slice (same order as slices), or None for a skipped slice:
        angle_deg       - the slice's angle
        radius, rms     - circle radius and RMS distance of the points from it (cloud units)
        centre_2d       - (cu, cv) in the slice's plane
        centre_3d       - circle centre in the cloud's frame
        n_points        - points used
        circle_points   - (n_circle, 3) points around the circle, for drawing
    """
    x_hat = np.array([1.0, 0.0, 0.0])
    circles = []
    print("best-fit circles:")
    for k, s in enumerate(slices):
        if len(s["uv"]) < max(3, min_points):
            print(f"  slice {k} (angle {s['angle_deg']:6.1f} deg): {len(s['uv'])} points - too few, skipped")
            circles.append(None)
            continue
        cu, cv, r, rms = _fit_circle_2d(s["uv"])
        d = s["direction"]
        c3 = centre + cu * x_hat + cv * d
        t = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
        ring = c3 + r * (np.outer(np.cos(t), x_hat) + np.outer(np.sin(t), d))
        circles.append(dict(angle_deg=s["angle_deg"], radius=r, rms=rms, centre_2d=(cu, cv), centre_3d=c3,
                            n_points=len(s["uv"]), circle_points=ring))
        print(f"  slice {k} (angle {s['angle_deg']:6.1f} deg): r = {r:.4f}  rms = {rms:.4f}  "
              f"centre [{c3[0]:.4f}, {c3[1]:.4f}, {c3[2]:.4f}]  ({len(s['uv'])} points)")
    rs = [c["radius"] for c in circles if c]
    if rs:
        print(f"  radius over {len(rs)} slices: mean {np.mean(rs):.4f}, std {np.std(rs):.4f}, "
              f"min {min(rs):.4f}, max {max(rs):.4f}")
    return circles


def save_circles(circles, out_file):
    """Save the circles from fit_circle_to_cloud to a CSV file: one row per slice with its angle (degrees),
    the circle centre (x, y, z, cloud units) and radius, plus the RMS fit error and points used.
    Skipped slices (None) are not written. Returns the number of rows written."""
    os.makedirs(os.path.dirname(os.path.abspath(out_file)), exist_ok=True)
    rows = 0
    with open(out_file, "w", newline="") as f:
        f.write("slice,angle_deg,centre_x,centre_y,centre_z,radius,rms,n_points\n")
        for k, c in enumerate(circles):
            if c is None:
                continue
            x, y, z = c["centre_3d"]
            f.write(f"{k},{c['angle_deg']:.3f},{x:.6f},{y:.6f},{z:.6f},{c['radius']:.6f},"
                    f"{c['rms']:.6f},{c['n_points']}\n")
            rows += 1
    print(f"saved {rows} circles to {out_file}")
    return rows


def load_circles(circles_file):
    """Read a CSV written by save_circles. Returns a dict of numpy arrays, one per column
    (slice, angle_deg, centre_x, centre_y, centre_z, radius, rms, n_points)."""
    data = np.genfromtxt(circles_file, delimiter=",", names=True, ndmin=1)
    if data.size == 0:
        raise ValueError(f"no circles in {circles_file}")
    return {name: np.atleast_1d(data[name]) for name in data.dtype.names}


def plot_latitude_measure(circles_file, mirror=True, out_png=None, show=True):
    """For every circle (row) in a save_circles CSV, plot the point of latitude given by its radius and
    slice angle, and the best-fit ellipse through those points on the same chart.

    For a row with radius r and slice angle a (angle_deg):
        measure  x = r * cos(a)         (horizontal axis)
                 y = r * sin(a)         (vertical axis, so each point sits at angle a, distance r from 0)
    The slices only cover 0 - 180 degrees (a slice at a + 180 is the same plane), so with mirror=True each
    point is also drawn at (-x, -y), the same circle seen from the opposite side; this closes the shape
    and gives the ellipse fit points all the way round.
    The ellipse is found by fit_ellipse (t_4_a_lidar_utils_curve.py).

    Returns (x, y, ellipse) with ellipse = (cx, cy, a, b, angle_deg, rms) or None if it could not be fitted.
    """
    import matplotlib.pyplot as plt
    from t_4_a_lidar_utils_curve import ellipse_points, fit_ellipse

    c = load_circles(circles_file)
    r, ang = c["radius"], np.radians(c["angle_deg"])
    x, y = r * np.cos(ang), r * np.sin(ang)
    print(f"{circles_file}: {len(r)} circles")
    print("  slice  angle_deg   radius    r*cos(a)   r*sin(a)")
    for s, a_deg, rr, xx, yy in zip(c["slice"].astype(int), c["angle_deg"], r, x, y):
        print(f"  {s:5d}  {a_deg:9.2f}  {rr:8.4f}  {xx:9.4f}  {yy:9.4f}")

    pts = np.column_stack([x, y])
    if mirror:
        pts = np.vstack([pts, -pts])
    ellipse = None
    if len(pts) >= 5:
        try:
            ellipse = fit_ellipse(pts)
        except (ValueError, np.linalg.LinAlgError) as e:
            print(f"  no ellipse fitted: {e}")
    else:
        print(f"  only {len(pts)} points - an ellipse needs at least 5")
    if ellipse:
        ecx, ecy, ea, eb, eang, erms = ellipse
        print(f"  best-fit ellipse: centre ({ecx:.4f}, {ecy:.4f})  semi-axes a = {ea:.4f}, b = {eb:.4f}  "
              f"major axis at {eang:.1f} deg  rms {erms:.4f}")

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(x, y, "o", color="tab:red", label="r cos(a), r sin(a)")
    if mirror:
        ax.plot(-x, -y, "o", mfc="none", color="tab:red", label="mirrored (a + 180 deg)")
    for xx, yy, a_deg in zip(x, y, c["angle_deg"]):
        ax.annotate(f"{a_deg:.0f}°", (xx, yy), textcoords="offset points", xytext=(5, 5), fontsize=8)
    if ellipse:
        e = ellipse_points(*ellipse[:5], n=400)
        ax.plot(e[:, 0], e[:, 1], "-", color="tab:blue",
                label=f"best-fit ellipse a = {ellipse[2]:.3f}, b = {ellipse[3]:.3f}")
    ax.plot(0, 0, "k+", ms=10)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.set_xlabel("r cos(angle)  (m)")
    ax.set_ylabel("r sin(angle)  (m)")
    ax.set_title(f"points of latitude and best-fit ellipse\n{os.path.basename(circles_file)}")
    ax.legend(loc="best", fontsize=9)
    if out_png:
        os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
        fig.savefig(out_png, dpi=120, bbox_inches="tight")
        print(f"  saved {out_png}")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return x, y, ellipse


def radius_colour(r, r_min, r_max):
    """Colour graded by radius: red [1, 0, 0] for the smallest, blue [0, 0, 1] for the largest, mixed
    linearly in between (purple half way). All radii equal -> red."""
    t = 0.0 if r_max - r_min < 1e-12 else (r - r_min) / (r_max - r_min)
    t = float(np.clip(t, 0.0, 1.0))
    return [1.0 - t, 0.0, t]


def view_circles(pcd_set, centre, slices, circles, title="best-fit circles"):
    """Each slice's points, its best-fit circle and the circle's centre (small sphere) coloured by the
    circle's radius, red = smallest through to blue = largest; the slicing centre (smallest x) as a black
    sphere. The original cloud is not drawn (pcd_set is only used to size the markers and axes).
    Slices without a circle are drawn dark grey."""
    pts = _as_points(pcd_set)
    geoms = []
    size = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    rs = [c["radius"] for c in circles if c is not None]
    r_min, r_max = (min(rs), max(rs)) if rs else (0.0, 0.0)
    print(f"viewer colours by radius: red = smallest ({r_min:.4f}) -> blue = largest ({r_max:.4f})")
    for k, (s, c) in enumerate(zip(slices, circles)):
        col = [0.3, 0.3, 0.3] if c is None else radius_colour(c["radius"], r_min, r_max)
        sp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s["points"]))
        sp.paint_uniform_color(col)
        geoms.append(sp)
        if c is None:
            continue
        ring = c["circle_points"]
        n = len(ring)
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(ring),
                                  o3d.utility.Vector2iVector([[i, (i + 1) % n] for i in range(n)]))
        ls.paint_uniform_color(col)
        dot = o3d.geometry.TriangleMesh.create_sphere(radius=size / 300)
        dot.translate(c["centre_3d"]); dot.paint_uniform_color(col)
        geoms += [ls, dot]
    for k in sorted((k for k, c in enumerate(circles) if c is not None), key=lambda k: circles[k]["radius"]):
        col = radius_colour(circles[k]["radius"], r_min, r_max)
        print(f"  slice {k}: angle {slices[k]['angle_deg']:6.1f} deg, r = {circles[k]['radius']:.4f}, "
              f"colour [{col[0]:.2f}, {col[1]:.2f}, {col[2]:.2f}]")
    ball = o3d.geometry.TriangleMesh.create_sphere(radius=size / 150)
    ball.translate(centre); ball.paint_uniform_color([0, 0, 0])
    geoms.append(ball)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=size / 5))   # x red, y green, z blue
    o3d.visualization.draw_geometries(geoms, window_name=title, width=1280, height=800)


def print_slices(centre, slices, slice_width):
    print(f"centre (smallest x) = [{centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f}]")
    print(f"{len(slices)} slices, width {slice_width}:")
    for s in slices:
        print(f"  angle {s['angle_deg']:6.1f} deg   {len(s['indices']):7d} points")


def view_slices(pcd_set, centre, slices, title="slices"):
    """Whole cloud in light grey, each slice in its own colour, the centre as a small black sphere."""
    pts = _as_points(pcd_set)
    base = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    base.paint_uniform_color([0.85, 0.85, 0.85])
    geoms = [base]
    cmap = [[1, 0, 0], [0, 0.7, 0], [0, 0, 1], [1, 0.6, 0], [0.6, 0, 0.8], [0, 0.8, 0.8], [0.8, 0.8, 0], [1, 0, 1]]
    for k, s in enumerate(slices):
        sp = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s["points"]))
        sp.paint_uniform_color(cmap[k % len(cmap)])
        geoms.append(sp)
        print(f"  slice {k}: angle {s['angle_deg']:.1f} deg  colour {cmap[k % len(cmap)]}")
    size = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0
    ball = o3d.geometry.TriangleMesh.create_sphere(radius=size / 150)
    ball.translate(centre); ball.paint_uniform_color([0, 0, 0])
    geoms.append(ball)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(size=size / 5))   # sensor axes x red, y green, z blue
    o3d.visualization.draw_geometries(geoms, window_name=title)


def main(argv):
    files = [a for a in argv if a.lower().endswith((".pcd", ".ply", ".xyz", ".pts"))]
    opts = dict(a.lower().split("=", 1) for a in argv
                if re.fullmatch(r"(num_slices|slice_width)=\d*\.?\d+", a.lower()))
    if len(files) != 1:
        sys.exit(__doc__)
    pcd_set = o3d.io.read_point_cloud(files[0])
    num_slices = int(opts.get("num_slices", 6))
    slice_width = float(opts.get("slice_width", 0.01))
    print(f"{files[0]}: {len(pcd_set.points)} points")
    centre, slices = slice_through_centre(pcd_set, num_slices, slice_width)
    print_slices(centre, slices, slice_width)
    if "nogui" not in [a.lower() for a in argv]:
        view_slices(pcd_set, centre, slices, title=files[0])
    return centre, slices


if __name__ == "__main__":
    main(sys.argv[1:])
