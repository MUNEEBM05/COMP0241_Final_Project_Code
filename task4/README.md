# Task 4: landing speed

This folder has the code and results for Task 4 of the report (Section 4). Part 4a measures the size of Helios from a
LiDAR scan. Part 4b uses that size and the rotation period from Task 3 to find how fast the surface moves.

## Quick start (no videos needed)

Set up the environment as described in the [main README](../README.md). These scripts need `open3d`, which is in
`requirements.txt`. Run every command from the **repo root**, not from this folder.

This draws the radius of Helios in every direction from the saved results, and fits an ellipse to it:

```
python task4/t_4_a_plot_latitude.py task4/t_4_a_curves/best_fit_radial_circles.csv
```

It should print `a = 4.5987, b = 4.3937`. These are half the width and half the height in metres, so Helios is
**9.20 m wide and 8.79 m tall**.

## 4a: how the diameter is found

The LiDAR only sees the front of Helios, so the diameter cannot be read straight from the scan. Instead:

1. Helios is cut out of the scan with a box.
2. It is cut into 180 thin slices, one per degree, all going through the point nearest to the LiDAR.
3. A circle is fitted to each slice, which fills in the part that the LiDAR cannot see.
4. An ellipse is fitted to the 180 radii. Slice 0 is horizontal and slice 90 is vertical.

The scan is `data/lidar/t_4_a_lidar_raw_mw/lidar_floor6_02.las`, taken from the 6th floor with a Livox Mid-70. It was
shared by Group 1 (Mathilda Weston) on the module forum, and it comes with the repo.

### Running each step

The commands below save to `outputs/task4/`, so the saved results in this folder stay as they are. Each one takes a few
seconds.

**Step 1.** Cut out Helios. The six numbers are the box limits in metres (x, y and z). The script is in `task2/`
because Task 2c uses it too.

```
python task2/t_2_c_lidar_utils_box_ja.py data/lidar/t_4_a_lidar_raw_mw/lidar_floor6_02.las 15 19 -5 6 -5 4 outputs/task4/helios.pcd
```

**Steps 2 and 3.** Make 180 slices, each 0.01 m thick, and fit a circle to each one.

```
python task4/t_4_a_create_slices_radial.py outputs/task4/helios.pcd 0.01 180 outputs/task4/slices/radial_slice.pcd outputs/task4/circles.csv
```

**Step 4.** Fit the ellipse and draw the plot.

```
python task4/t_4_a_plot_latitude.py outputs/task4/circles.csv
```

**To look at any scan or slice:**

```
python task4/t_4_a_view_pcd.py task4/t_4_a_slices/radial_slice_0.pcd
```

Each command opens a window. In the 3D ones, drag with the left mouse button to rotate, scroll to zoom, and press `Q` to
close. The circles window (steps 2 and 3) is coloured by radius, from red (smallest) to blue (largest). Add `nogui` to
the end of steps 1 to 4 to skip the windows.

## 4b: surface speed

There is no script for 4b, as it is one formula:

```
speed = (2 * pi / T) * a * cos(latitude)
```

- `T = 447.7 s` is the period timed by hand in Task 3b (`task3_rotation/results/3b/3b_summary.csv`).
- `a = 4.60 m` is half the width of Helios from 4a.

| Latitude | Speed (m/s) |
|---|---|
| 0° (equator) | 0.065 |
| 30° (the example in the report) | 0.056 |
| 60° | 0.032 |
| 90° (pole) | 0 |

This is the speed from the rotation only. The extra speed from the swing is worked out in the report's appendix.

## Files in this folder

| File or folder | What it is |
|---|---|
| `t_4_a_create_slices_radial.py` | Steps 2 and 3 |
| `t_4_a_plot_latitude.py` | Step 4 |
| `t_4_a_view_pcd.py` | Opens a scan or a slice in 3D |
| `t_4_a_lidar_utils.py`, `t_4_a_lidar_utils_curve.py` | Functions used by the scripts above |
| `t_4_a_create_slices_horizontal.py` | Cuts horizontal layers instead. Not needed for the 4a result |
| `t_4_a_lidar_box/` | Helios cut out of the scan (step 1) |
| `t_4_a_slices/` | The 180 slices, and 10 horizontal layers |
| `t_4_a_curves/best_fit_radial_circles.csv` | The radius of each slice, used for the report |
