"""Cut a point cloud into parallel slices (e.g. horizontal layers) and save each slice as a .pcd file.

    python t_4_a_create_slices_horizontal.py INPUT.pcd OUTPUT NUM_SLICES SLICE_WIDTH NX NY NZ

    INPUT.pcd    point cloud to slice
    OUTPUT       where to write the slices; each name ends with the loop counter k
                   - a .pcd file path, e.g. t_4_a_slices/ball.pcd -> t_4_a_slices/ball_0.pcd, ball_1.pcd, ...
                   - a folder,        e.g. t_4_a_slices          -> t_4_a_slices/slice_0.pcd, slice_1.pcd, ...
    NUM_SLICES   number of slices, e.g. 10
    SLICE_WIDTH  thickness of each slice in the cloud's units (m), e.g. 0.01;
                 0 = touching slices that fill the whole cloud (thickness = cloud depth / NUM_SLICES)
    NX NY NZ     the plane normal (any length): use the vertical direction for horizontal layers,
                 e.g. 0 0 1 if z is up, 1 0 0 if x is up

The slices are parallel to the plane with that normal, all SLICE_WIDTH thick, evenly spaced from the furthest
point below the plane (slice 0) to the furthest point above (the last slice); see slice_through_plane in t_4_a_lidar_utils.py.
"""
import argparse

import open3d as o3d

from t_4_a_lidar_utils import slice_through_plane


def create_slices_horizontal(pcd_path, out_path, num_slices, slice_width, normal):
    """Read the cloud at pcd_path and cut it with slice_through_plane, which saves one .pcd per slice.
    slice_width None (or 0) = touching slices that fill the cloud. Returns (slices, saved file paths)."""
    pcd_set = o3d.io.read_point_cloud(pcd_path)
    if len(pcd_set.points) == 0:
        raise SystemExit(f"No points read from {pcd_path}")
    print(f"{pcd_path}: {len(pcd_set.points)} points")
    slices = slice_through_plane(pcd_set, normal, num_slices, slice_width=slice_width or None, out_path=out_path)
    return slices, [s["path"] for s in slices if s["path"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcd_path", help="input point cloud (.pcd)")
    ap.add_argument("out_path", help="output .pcd base name or folder")
    ap.add_argument("num_slices", type=int, help="number of slices")
    ap.add_argument("slice_width", type=float, help="slice thickness in the cloud's units (m); 0 = touching slices")
    ap.add_argument("normal", type=float, nargs=3, metavar=("NX", "NY", "NZ"), help="plane normal")
    a = ap.parse_args(argv)
    if a.num_slices < 1:
        ap.error("num_slices must be >= 1")
    if a.slice_width < 0:
        ap.error("slice_width must be >= 0")
    if not any(a.normal):
        ap.error("the normal must not be 0 0 0")
    return create_slices_horizontal(a.pcd_path, a.out_path, a.num_slices, a.slice_width, a.normal)


if __name__ == "__main__":
    main()
