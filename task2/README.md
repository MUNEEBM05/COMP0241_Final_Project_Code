# Task 2: centre point and height

This folder has the code and results for Task 2 of the report (Section 2). It finds the centre of Helios in a photo
(2a), tracks that centre to measure the swing (2b), and measures the height above the ground in two ways (2c).

## Quick start (no videos needed)

Set up the environment as described in the [main README](../README.md). Run every command from the **repo root**, not
from this folder.

```
python task2/t_2_a_centroid.py
python task2/t_2_b_swing_analysis.py task2/t_2_b_swing_data/swing_data_from_gf.csv --min-sep 15 --from-time 40 --to-time 300
python task2/t_2_c_height_lidar.py task2/t_2_c_lidar_box/helios_wall_y_20261209_122424_01.pcd task2/t_2_c_lidar_box/helios_wall_z_20261209_122424_01.pcd task2/t_2_c_lidar_box/helios_sphere_20261209_122424_01.pcd
```

| Command | What it should print |
|---|---|
| 1 (2a) | The centre of one Helios photo, about (919, 541) with all three methods |
| 2 (2b) | A swing period of about 24.05 s along the best-fit line |
| 3 (2c) | A height of about 21.21 m from the LiDAR |

Each command opens a window. Close it to finish. In the 3D one, drag to rotate, scroll to zoom, and press `Q` to close.

## 2a: centre point

`t_2_a_centroid.py` makes the mask with
[`Helios_Segmentation/seg_helios.py`](../Helios_Segmentation/seg_helios.py) and finds its centre in three ways: the
centre of mass, the middle of the outline's width and height, and the centre of a fitted ellipse. We use the centre of
mass in the rest of Task 2. To try another photo, change `image_name` near the top of the script.

## 2b: swing

**Step 1. Track the centre through the video** (needs the video, can take over 20 minutes).

```
python task2/t_2_b_swing_data.py --out outputs/task2/swing_data_from_gf.csv
```

It uses `data/arducam/videos/Synced_videos/NEW/synced_bottom_ground_floor_25min.mp4`, which is too big for the repo (see
the [main README](../README.md)). The centre is saved every 30 frames, about once a second. To use another video, put its
path straight after the script name.

**Step 2. Find the period and the amplitude** from the saved positions (no video needed). These make the two halves of
Table 1 in the report:

```
python task2/t_2_b_swing_analysis.py task2/t_2_b_swing_data/swing_data_from_gf.csv --min-sep 15
python task2/t_2_b_swing_analysis.py task2/t_2_b_swing_data/swing_data_from_gf.csv --min-sep 15 --from-time 40 --to-time 300
```

| Part of the video | Period from maxima (s) | Period from minima (s) | Amplitude from maxima (px) | Amplitude from minima (px) |
|---|---|---|---|---|
| All 25 minutes | 24.10 | 24.16 | 2.01 | 2.03 |
| 40 to 300 s | 24.05 | 24.07 | 2.54 | 2.60 |

- The results are saved as a `.txt` file next to the `.csv`, replacing the one that is there. The numbers stay the same.
- `--min-sep 15` keeps only the biggest peak in any 15 seconds.
- Add `--no-plot` to skip the plot. In the plot, the tick boxes show or hide each part.

## 2c: height from the stereo cameras

```
python task2/t_2_c_height_stereo.py data/stereo/long_stereo/sun_pairs/left data/stereo/long_stereo/sun_pairs/right calib=data/stereo/long_stereo/calibration/stereo_calibration.npz x0=650 x1=820 y0=290 y1=480 n=10 nogui out=outputs/task2/box_z.csv
```

This works through all 181 image pairs and takes a few minutes. For each pair it finds the depth of every pixel in a
box over the middle of Helios, and saves the lowest value and the mean of the 10 lowest. The report takes the mean of the
10 lowest of these means, which is **22.07 m**. Our saved results are in `t_2_c_helios_pairs/`.

To look at one pair and measure on it by clicking, leave out `nogui` and `out=` and add its number, for example `pair=51`.

The script also saves a picture of each step in `stereo_steps/`, replacing the ones that are there.

## 2c: height from the LiDAR

The scan is `data/lidar/t_2_c_lidar_raw_ys/capture_20261209_122424.pcd`, taken from the ground floor with a Livox
Mid-70. It was shared by Group 3 (Yousef Sammour), and it comes with the repo.

**Step 1. Cut out two walls and Helios.** The six numbers are the box limits in metres (x, y and z).

```
python task2/t_2_c_lidar_utils_box_ja.py data/lidar/t_2_c_lidar_raw_ys/capture_20261209_122424.pcd 15 25 -2 8 -9 -8 outputs/task2/wall_y.pcd
python task2/t_2_c_lidar_utils_box_ja.py data/lidar/t_2_c_lidar_raw_ys/capture_20261209_122424.pcd 12 20 -3.9 -2 -8 5 outputs/task2/wall_z.pcd
python task2/t_2_c_lidar_utils_box_ja.py data/lidar/t_2_c_lidar_raw_ys/capture_20261209_122424.pcd 20 25 -4.5 6 -4 3 outputs/task2/helios.pcd
```

**Step 2. Find the height.** The two walls give the true vertical, and the height is the lowest point of Helios along it.

```
python task2/t_2_c_height_lidar.py outputs/task2/wall_y.pcd outputs/task2/wall_z.pcd outputs/task2/helios.pcd
```

The last line should give a minimum x of about **21.21 m**. The third decimal changes between runs, because the walls are
fitted from random points. Add `nogui` to any of these commands to skip the 3D window.

## Files in this folder

| File or folder | What it is |
|---|---|
| `t_2_a_centroid.py` | 2a |
| `t_2_b_swing_data.py`, `t_2_b_swing_analysis.py` | 2b, steps 1 and 2 |
| `t_2_c_height_stereo.py` | 2c, stereo |
| `t_2_c_lidar_utils_box_ja.py`, `t_2_c_height_lidar.py` | 2c, LiDAR, steps 1 and 2. Task 4a uses the first one too |
| `mask_utils_ja.py` | Functions for cutting and thinning out videos |
| `t_2_b_swing_data/` | Saved positions and swing results. `swing_data_from_gf` is the one in the report |
| `t_2_c_helios_pairs/` | Saved stereo heights |
| `t_2_c_lidar_box/` | The walls and Helios cut out of the scan |
| `stereo_steps/` | A picture of each stereo step for one pair |
| `swing_periods_Video from ....txt` | Earlier tests on other videos, not used in the report |
| `lab3b_dynprog.py` | Code from Lab 3b, not used here |
