"""Find the normals of two walls, each in its own LiDAR point cloud (RANSAC, then SVD refinement).

    python t_2_c_height_lidar.py WALL1 WALL2 SUNBASE
    add "thresh=0.02" to set the RANSAC inlier distance (cloud units), "nogui" to skip the viewer

WALL1 / WALL2 / SUNBASE are anything load_pcd reads (.pcd / .ply / .xyz / .pts, .las, .lvx / .lvx2), each
already cropped to one wall / the sun base (e.g. saved with t_2_c_lidar_utils_box_ja.py).
In the viewer, wall 1 inliers are red, wall 2 inliers green, outliers grey, the sun base orange, and each
wall normal is a blue line from its wall's centroid. The original sensor axes are drawn at the origin
(X red, Y green, Z blue). From the origin, the vertical (wall 1 normal x wall 2 normal) is a cyan line
and the sensor X axis is a magenta line.
"""
import sys
from pathlib import Path

import numpy as np
import open3d as o3d

from t_2_c_lidar_utils_box_ja import load_pcd


def fit_plane_svd(points):
    """Least-squares plane fit. Returns (unit normal, centroid).

    The normal is the right singular vector with the smallest singular value
    of the mean-centred points (the direction of least variance).
    """
    centroid = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centroid, full_matrices=False)
    return vt[-1], centroid


def get_wall_normal(points, dist_thresh=0.02, n_iters=1000, seed=None):
    """Estimate the normal of a wall from an (N, 3) point cloud.

    1. RANSAC: repeatedly fit a plane through 3 random points and keep the one
       with the most inliers (|distance to plane| < dist_thresh, same units as
       the points). This rejects clutter / points not on the wall.
    2. SVD: refine by a least-squares plane fit to the RANSAC inliers.

    Returns (normal, centroid, inlier_mask). The normal is a unit vector,
    oriented to point back towards the sensor origin.
    """
    points = np.asarray(points, dtype=float)[:, :3]
    if len(points) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    rng = np.random.default_rng(seed)

    # 1. RANSAC to remove non-surface points (clutter, other walls, etc.)
    best_inliers = None
    best_count = 0
    for _ in range(n_iters):
        p0, p1, p2 = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        norm = np.linalg.norm(n)
        if norm < 1e-12:  # collinear sample
            continue
        n /= norm
        inliers = np.abs((points - p0) @ n) < dist_thresh
        count = inliers.sum()
        if count > best_count:
            best_count, best_inliers = count, inliers

    if best_inliers is None or best_count < 3:
        raise RuntimeError("RANSAC failed to find a plane")

    # 2. Fit plane to inliers using SVD for a more accurate normal and centroid
    normal, centroid = fit_plane_svd(points[best_inliers])

    # Final inlier set from the refined plane
    inliers = np.abs((points - centroid) @ normal) < dist_thresh

    # Consistent orientation: face the sensor (origin)
    if np.dot(normal, -centroid) < 0:
        normal = -normal

    return normal, centroid, inliers


WALL_COLOURS = ([1.0, 0.0, 0.0], [0.0, 0.8, 0.0])  # wall 1 red, wall 2 green


def fit_wall_file(path, thresh=0.02, label="wall"):
    """Load one wall's point cloud, fit its plane and print the result.
    Returns (pcd, normal, centroid, inliers)."""
    pcd = load_pcd(path)
    points = np.asarray(pcd.points)
    normal, centroid, inliers = get_wall_normal(points, dist_thresh=thresh)
    resid = (points[inliers] - centroid) @ normal
    print(f"{label}: {inliers.sum()} of {len(points)} points are inliers (thresh {thresh})")
    print(f"  normal   = [{normal[0]: .4f}, {normal[1]: .4f}, {normal[2]: .4f}]")
    print(f"  centroid = [{centroid[0]: .4f}, {centroid[1]: .4f}, {centroid[2]: .4f}]")
    print(f"  distance from sensor to wall plane = {abs(centroid @ normal):.4f}")
    print(f"  inlier RMS distance to plane = {np.sqrt(np.mean(resid ** 2)):.4f}")
    return pcd, normal, centroid, inliers


# Derived vectors (normals, vertical, X axis) are drawn as cylinders, because the Open3D viewer ignores
# line width on most drivers (LineSets are always 1 px). A 1 px line is roughly scene_size / 1000 wide
# at the default zoom; LINE_THICKNESS = 3 makes them ~3x that. Raise it for thicker lines.
LINE_THICKNESS = 3


def _line(start, end, colour, scene_size):
    """A coloured line segment from start to end, drawn as a cylinder LINE_THICKNESS 'pixels' wide."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    d = end - start
    length = np.linalg.norm(d)
    radius = 0.5 * LINE_THICKNESS * scene_size / 1000
    cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length, resolution=12)
    # create_cylinder points along +Z, centred on the origin: rotate Z onto d, then move to the midpoint
    z = np.array([0.0, 0.0, 1.0])
    u = d / length
    axis = np.cross(z, u)
    s, c = np.linalg.norm(axis), z @ u
    if s < 1e-9:
        R = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        axis /= s
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(axis * np.arctan2(s, c))
    cyl.rotate(R, center=np.zeros(3))
    cyl.translate(start + d / 2)
    cyl.paint_uniform_color(colour)
    cyl.compute_vertex_normals()
    return cyl


SUN_COLOUR = [1.0, 0.6, 0.0]  # sun base orange
SUN_GROUND_COLOUR = [0.55, 0.3, 0.0]  # sun base shifted by the sensor height, brown
SUN_VERTICAL_COLOUR = [0.5, 0.2, 0.8]  # shifted sun base in the vertical frame, purple


# Height of the LiDAR origin above the ground, along the LiDAR X axis. In metres, matching LVX clouds
# (load_pcd converts LVX mm -> m); use 81.0 if a cloud is in mm.
SENSOR_HEIGHT = 0.081
VERTICAL_COLOUR = [0.0, 0.8, 0.8]  # vertical cyan
PROJ_X_COLOUR = [1.0, 0.0, 1.0]  # projected x axis magenta


def _scene_size(clouds):
    """Diagonal of the bounding box around all the clouds' points and the origin (sets axis / arrow lengths)."""
    pts = np.vstack([np.asarray(pcd.points) for pcd in clouds] + [np.zeros((1, 3))])
    return np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))


def _wall_geoms(walls):
    """Named components for the walls: each wall's points (inliers coloured per wall, outliers grey),
    each wall's normal as a blue line from its centroid, and the original sensor axes at the origin
    (X red, Y green, Z blue). Returns a list of (name, geometry)."""
    comps = []
    size = _scene_size([pcd for pcd, *_ in walls])
    for i, (pcd, normal, centroid, inliers) in enumerate(walls):
        pts = np.asarray(pcd.points)
        colours = np.full((len(pts), 3), 0.6)
        colours[inliers] = WALL_COLOURS[i % len(WALL_COLOURS)]
        shown = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        shown.colors = o3d.utility.Vector3dVector(colours)

        length = 0.5 * np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))
        colour_name = ("red", "green")[i % 2]
        comps.append((f"wall {i + 1} points ({colour_name} inliers, grey outliers)", shown))
        comps.append((f"wall {i + 1} normal (blue line)",
                      _line(centroid, centroid + length * normal, [0.0, 0.0, 1.0], size)))
    comps.append(("sensor axes (X red, Y green, Z blue)",
                  o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1 * size)))
    return comps


def _show(comps, title):
    """Open the viewer with keys 1-9 and 0 toggling each named component on and off.
    comps: list of (name, geometry). The Open3D viewer that works here cannot draw buttons or text,
    so the key list doubles as the colour legend and is printed to the console."""
    keys = "1234567890"  # the 10th component is on key 0
    comps = comps[:len(keys)]
    print("viewer keys (press in the viewer window to show / hide):")
    for key, (name, _) in zip(keys, comps):
        print(f"  {key}  {name}")

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=title)
    for _, geom in comps:
        vis.add_geometry(geom)
    visible = [True] * len(comps)

    def toggler(i):
        def toggle(vis):
            geom = comps[i][1]
            if visible[i]:
                vis.remove_geometry(geom, reset_bounding_box=False)
            else:
                vis.add_geometry(geom, reset_bounding_box=False)
            visible[i] = not visible[i]
            print(f"  {'shown' if visible[i] else 'hidden'}: {comps[i][0]}")
            return True
        return toggle

    for i in range(len(comps)):
        vis.register_key_callback(ord(keys[i]), toggler(i))
    vis.run()
    vis.destroy_window()


def view_walls(walls, title="walls"):
    """walls: list of (pcd, normal, centroid, inliers). Shows the walls, their normals and the
    original sensor axes."""
    _show(_wall_geoms(walls), title)


def get_vertical(n1, n2):
    """Unit vector along the line where the two wall planes meet: n1 x n2, normalised.
    For two vertical walls this is the vertical direction. In this setup the LiDAR X axis points
    (roughly) up, so the vertical is oriented to agree with sensor X: its x component is >= 0."""
    v = np.cross(n1, n2)
    norm = np.linalg.norm(v)
    if norm < 1e-6:
        raise ValueError("wall normals are (nearly) parallel - cross product is undefined")
    v /= norm
    if v[0] < 0:
        v = -v
    return v


def lidar_to_vertical(points, v):
    """Express (N, 3) LiDAR-frame points in the vertical frame, where X is the vertical.

    Axes of the vertical frame, written in LiDAR coordinates:
      X' = v                                  (the vertical, from get_vertical)
      Y' = sensor Y with its vertical part removed, normalised  (horizontal)
      Z' = X' x Y'                            (horizontal, completes a right-handed frame)
    The origin stays at the sensor. A point's x' is its height along the true vertical.
    Returns (points_in_vertical_frame, R), where R has X', Y', Z' as rows (p_vert = R @ p_lidar).
    """
    y = np.array([0.0, 1.0, 0.0])
    yh = y - (y @ v) * v
    norm = np.linalg.norm(yh)
    if norm < 1e-6:
        raise ValueError("vertical is (nearly) along the sensor Y axis - choose another reference axis")
    yh /= norm
    R = np.vstack([v, yh, np.cross(v, yh)])
    return np.asarray(points) @ R.T, R


def cloud_to_vertical(pcd, v):
    """A copy of an Open3D cloud with its points expressed in the vertical frame (see
    lidar_to_vertical: X = vertical, origin unchanged). The original cloud is left unchanged.
    Prints the new centroid and returns (cloud_in_vertical_frame, centroid)."""
    pts, _ = lidar_to_vertical(np.asarray(pcd.points), v)
    out = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    centroid = pts.mean(axis=0)
    print("sun base shifted, in the vertical frame (X = vertical):")
    print(f"  centroid = [{centroid[0]: .4f}, {centroid[1]: .4f}, {centroid[2]: .4f}]")
    return out, centroid


def print_vertical(v):
    """Print the vertical unit vector (the vertical frame's X axis, in LiDAR coordinates) and the angle
    between it and the LiDAR X axis. Returns the angle in degrees."""
    angle = np.degrees(np.arccos(np.clip(v[0] / np.linalg.norm(v), -1.0, 1.0)))
    print("vertical unit vector (vertical-frame X, in LiDAR coordinates):")
    print(f"  v = [{v[0]: .4f}, {v[1]: .4f}, {v[2]: .4f}]   |v| = {np.linalg.norm(v):.4f}")
    print(f"  angle between vertical X and LiDAR X = {angle:.2f} deg")
    return angle


def print_min_x(named_clouds, label="sun base"):
    """Print the minimum x value over all points of each (name, cloud), and the point it belongs to.
    Returns a dict name -> min x."""
    print(f"{label}: minimum x over all points")
    result = {}
    for name, pcd in named_clouds:
        pts = np.asarray(pcd.points)
        i = int(np.argmin(pts[:, 0]))
        result[name] = pts[i, 0]
        print(f"  {name:42s} min x = {pts[i, 0]: .4f}   at point [{pts[i, 0]: .4f}, {pts[i, 1]: .4f}, {pts[i, 2]: .4f}]")
    return result


def get_projected_x_sensor():
    """The X axis as defined by the sensor: [1, 0, 0] in sensor coordinates."""
    return np.array([1.0, 0.0, 0.0])


def load_sun_base(path):
    """Load the sun base point cloud and print its size and centroid. Returns (pcd, centroid)."""
    pcd = load_pcd(path)
    centroid = np.asarray(pcd.points).mean(axis=0)
    print(f"sun base: {len(pcd.points)} points")
    print(f"  centroid = [{centroid[0]: .4f}, {centroid[1]: .4f}, {centroid[2]: .4f}]")
    return pcd, centroid


def shift_to_ground(pcd, height=SENSOR_HEIGHT):
    """A copy of pcd translated by +height along the LiDAR X axis, so coordinates are measured from
    the ground below the sensor not from the sensor itself. The original cloud is left unchanged.
    Prints the shifted centroid and returns (shifted_pcd, centroid)."""
    shifted = o3d.geometry.PointCloud(pcd)  # copy
    shifted.translate([height, 0.0, 0.0])
    centroid = np.asarray(shifted.points).mean(axis=0)
    print(f"sun base shifted +{height} along X (ground frame):")
    print(f"  centroid = [{centroid[0]: .4f}, {centroid[1]: .4f}, {centroid[2]: .4f}]")
    return shifted, centroid


def view_vertical(n1, n2, walls=None, sun=None, title="vertical", sun_ground=None, sun_vertical=None):
    """Cross the two wall normals to get the vertical, and take the X axis from the sensor. Prints both
    and shows them as lines from the original sensor origin (vertical cyan, X magenta) together with
    the sensor axes, the walls and the sun base (orange) if given. Returns (vertical, x_axis)."""
    v = get_vertical(n1, n2)
    xp = get_projected_x_sensor()

    clouds = [pcd for pcd, *_ in walls] if walls else []
    comps = _wall_geoms(walls) if walls else []
    if sun is not None:
        shown = o3d.geometry.PointCloud(sun.points)
        shown.paint_uniform_color(SUN_COLOUR)
        comps.append(("sun base (orange)", shown))
        clouds.append(sun)
    if sun_ground is not None:
        shown = o3d.geometry.PointCloud(sun_ground.points)
        shown.paint_uniform_color(SUN_GROUND_COLOUR)
        comps.append(("sun base shifted by sensor height (brown)", shown))
        clouds.append(sun_ground)
    if sun_vertical is not None:
        shown = o3d.geometry.PointCloud(sun_vertical.points)
        shown.paint_uniform_color(SUN_VERTICAL_COLOUR)
        comps.append(("sun base shifted, in vertical frame (purple; read the axes as X' Y' Z')", shown))
        clouds.append(sun_vertical)
    length = 0.5 * _scene_size(clouds) if clouds else 1.0
    if not walls:
        comps.append(("sensor axes (X red, Y green, Z blue)",
                      o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2 * length)))
    comps.append(("vertical n1 x n2 (cyan line)", _line(np.zeros(3), length * v, VERTICAL_COLOUR, 2 * length)))
    comps.append(("sensor X axis (magenta line)", _line(np.zeros(3), length * xp, PROJ_X_COLOUR, 2 * length)))
    _show(comps, title)
    return v, xp


def main(argv):
    nogui = any(a.lower() == "nogui" for a in argv)
    thresh = 0.02
    for a in argv:
        if a.lower().startswith("thresh="):
            thresh = float(a.split("=", 1)[1])
    files = [a for a in argv if a.lower() != "nogui" and not a.lower().startswith("thresh=")]
    if len(files) != 3:
        sys.exit(__doc__)
    wall_files, sun_file = files[:2], files[2]

    walls = [fit_wall_file(f, thresh, label=f"wall {i + 1} ({Path(f).name})") for i, f in enumerate(wall_files)]
    sun, sun_centroid = load_sun_base(sun_file)
    sun_ground, sun_ground_centroid = shift_to_ground(sun)

    n1, n2 = walls[0][1], walls[1][1]
    angle = np.degrees(np.arccos(np.clip(abs(n1 @ n2), -1.0, 1.0)))
    print(f"angle between wall normals = {angle:.2f} deg")

    title = " + ".join(Path(f).name for f in files)
    v = get_vertical(n1, n2)
    xp = get_projected_x_sensor()
    print_vertical(v)
    sun_vertical, sun_vertical_centroid = cloud_to_vertical(sun_ground, v)
    print_min_x([("1) LiDAR original", sun),
                 ("2) sensor height shift", sun_ground),
                 ("3) sensor height shift + vertical frame", sun_vertical)])

    if not nogui:
        view_vertical(n1, n2, walls, sun, title=title)  # shifted / vertical-frame sun base clouds not shown
    return ([(normal, centroid) for _, normal, centroid, _ in walls], v, xp, sun_centroid,
            sun_ground, sun_ground_centroid, sun_vertical, sun_vertical_centroid)


if __name__ == "__main__":
    main(sys.argv[1:])
