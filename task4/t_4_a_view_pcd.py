"""Open a point cloud in an interactive 3-D viewer.

    python t_4_a_view_pcd.py CLOUD                              view the cloud
    python t_4_a_view_pcd.py CLOUD x0 x1 y0 y1 z0 z1            ...with a box drawn on (inside red, outside grey)
    add "crop" to show only the points inside the box, "frames=0:20" to pick LVX frames

CLOUD can be .pcd / .ply / .xyz / .pts, .las, or Livox .lvx / .lvx2 (all read by load_pcd).
The loading and viewing are reused from task2/t_2_c_lidar_utils_box_ja.py; this script only reads the
arguments. The console shows the number of points, the x/y/z extent and the lowest-x point (the centre
used by slice_through_centre in t_4_a_lidar_utils.py).

In the viewer: left-drag rotates, right-drag / ctrl-drag pans, scroll zooms, R resets the view, Q closes.
The axes are X red, Y green, Z blue.
"""
import sys
from pathlib import Path

# reuse the task2 LiDAR utilities (task2 is a sibling folder of task4)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "task2"))
from t_2_c_lidar_utils_box_ja import _is_number, load_pcd, lowest_x_point, view_pcd  # noqa: E402


def view_file(path, box=None, crop_only=False, frames=None):
    """Load the cloud at path and open the viewer. box = (x0, x1, y0, y1, z0, z1) or None.
    Returns the loaded cloud."""
    pcd = load_pcd(path, frames)
    lowest_x_point(pcd)
    x, y, z = (box[0:2], box[2:4], box[4:6]) if box else (None, None, None)
    view_pcd(pcd, x, y, z, crop_only=crop_only, title=Path(path).name)
    return pcd


def main(argv):
    frames = None
    for a in argv:
        if a.lower().startswith("frames="):
            lo, hi = a.split("=", 1)[1].split(":")
            frames = (int(lo or 0), int(hi) if hi else 10 ** 9)
    args = [a for a in argv if a.lower() != "crop" and not a.lower().startswith("frames=")]
    files = [a for a in args if not _is_number(a)]
    nums = [float(a) for a in args if _is_number(a)]
    if len(files) != 1 or len(nums) not in (0, 6):
        sys.exit(__doc__)
    return view_file(files[0], nums or None, crop_only="crop" in [a.lower() for a in argv], frames=frames)


if __name__ == "__main__":
    main(sys.argv[1:])
