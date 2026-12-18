"""Cut a point cloud into radial slices through its centre and save each slice as a .pcd file.

    python t_4_a_create_slices_radial.py INPUT.pcd SLICE_WIDTH NUM_SLICES OUTPUT CIRCLES.csv [nogui]

    INPUT.pcd    point cloud to slice
    SLICE_WIDTH  total thickness of each slice, in the cloud's units (metres), e.g. 0.01
    NUM_SLICES   number of slices, evenly spaced over 0-180 degrees about the x axis, e.g. 6
    OUTPUT       where to write the slices; each name ends with the slice's loop step number k
                   - a .pcd file path, e.g. t_4_a_slices/ball.pcd -> t_4_a_slices/ball_0.pcd, ball_1.pcd, ...
                   - a folder,        e.g. t_4_a_slices          -> t_4_a_slices/slice_0.pcd, slice_1.pcd, ...
    CIRCLES.csv  file for the best-fit circles (one row per slice), e.g. t_4_a_curves/ball_circles.csv

The centre is the point with the smallest x and every slice plane goes through it, parallel to the x axis
(see slice_through_centre in t_4_a_lidar_utils.py).
A best-fit circle is then found for every slice (fit_circle_to_cloud), saved to CIRCLES.csv (save_circles:
slice, angle_deg, centre_x/y/z, radius, rms, n_points) and all the circles are shown in a
viewer with the cloud (each slice and its circle in the same colour); add "nogui" to skip the viewer.
"""
import argparse

import open3d as o3d

from t_4_a_lidar_utils import fit_circle_to_cloud, print_slices, save_circles, slice_through_centre, view_circles


def create_slices_radial(pcd_path, slice_width, num_slices, out_path, circles_path, gui=True):
    """Read the cloud at pcd_path and slice it with slice_through_centre, which saves one .pcd per slice
    (names ending with the loop step: ball.pcd -> ball_0.pcd, ball_1.pcd, ...). Then fit a circle to every
    slice (fit_circle_to_cloud), save them to circles_path (save_circles) and, if gui, show all the
    circles in a viewer.
    Returns (centre, slices, circles, saved file paths)."""
    pcd_set = o3d.io.read_point_cloud(pcd_path)
    if len(pcd_set.points) == 0:
        raise SystemExit(f"No points read from {pcd_path}")
    print(f"{pcd_path}: {len(pcd_set.points)} points")

    centre, slices = slice_through_centre(pcd_set, num_slices, slice_width, out_path=out_path)
    print_slices(centre, slices, slice_width)
    circles = fit_circle_to_cloud(centre, slices)
    save_circles(circles, circles_path)
    if gui:
        view_circles(pcd_set, centre, slices, circles, title=f"best-fit circles - {pcd_path}")
    return centre, slices, circles, [s["path"] for s in slices if s["path"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcd_path", help="input point cloud (.pcd)")
    ap.add_argument("slice_width", type=float, help="slice thickness in the cloud's units (m)")
    ap.add_argument("num_slices", type=int, help="number of slices over 0-180 degrees")
    ap.add_argument("out_path", help="output .pcd base name or folder")
    ap.add_argument("circles_path", help="CSV file for the circles (slice angle, centre, radius)")
    ap.add_argument("nogui", nargs="?", choices=["nogui"], help="skip the viewer")
    a = ap.parse_args(argv)
    if a.slice_width <= 0 or a.num_slices < 1:
        ap.error("slice_width must be > 0 and num_slices >= 1")
    return create_slices_radial(a.pcd_path, a.slice_width, a.num_slices, a.out_path, a.circles_path,
                                gui=a.nogui is None)


if __name__ == "__main__":
    main()
