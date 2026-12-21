# COMP0241 Final Project

Group 8: Muneeb Musharaf, Jamie Atkinson and Samadrita (Sam) Basu.

This repo has the code, data and results for our report on Helios, the rotating Sun hanging in UCL Marshgate.
Each task has its own README with the commands to run and what they should print.

| Task | What it does | README |
|---|---|---|
| 1 | Extracts the globe from a photo as a mask | [`Task 1/README.md`](Task%201/README.md) |
| 2 | Finds the centre point, the swing and the height | [`task2/README.md`](task2/README.md) |
| 3 | Measures how long one rotation takes | [`task3_rotation/README.md`](task3_rotation/README.md) |
| 4 | Finds the size of Helios and the speed of its surface | [`task4/README.md`](task4/README.md) |

## Setup

1. Clone this repo. The test set comes with it in `Dataset_25/Dataset_25/`
   (Easy, Medium and Hard, each with `images/` and `masks/`).
2. Make the environment once, from the repo folder:

   ```
   conda create -n comp0241 python=3.9
   conda activate comp0241
   pip install -r requirements.txt
   ```

   If you already have the course's lab environment, activate it and run only the last line. It adds `open3d`,
   which the LiDAR scripts in Tasks 2 and 4 need.
3. Run every script from the repo root, for example `python task3_rotation/optical_flow/plot_3d.py`.
   In VS Code, pick the `comp0241` environment in the bottom-right Python version button first.

Start with the "Quick start" section of each task README, as those commands need no videos.

## Which videos are needed

The videos are too big for GitHub, so they are only on our OneDrive (see [Big data on OneDrive](#big-data-on-onedrive)).
Only these scripts need them:

| To run | Folder in `data/arducam/videos/` | Size |
|---|---|---|
| Task 2b tracking, and the main Task 3 scripts | `Synced_videos/NEW` | 2.2 GB |
| `check_3e.py` (Task 3e) | `live_3e` as well | 4.5 GB |
| The `solo_ground` option in Task 3 | `rotation_25min` | 2.1 GB |

## Layout

- `Task 1/`, `task2/`, `task3_rotation/`, `task4/` the code and results of each task
- `Helios_Segmentation/` Sam's code that makes the Helios masks used in Tasks 2 and 3. Its `Helios/` folder is the
  same 160 photos as `data/arducam/photos/second_visit_800p/`, and `helios_masks/` holds the masks it predicted
  (results, not ground truth).
- `capture_methods/` the scripts we used to take photos and record videos with the Arducam
- `Dataset_25/` the Task 1 test set from Moodle (do not edit)
- `data/` the Helios data we used (see below)
- `outside_data/` data shared by other groups. Optional, as no script uses it (see below)
- `outputs/` results made by the scripts (not uploaded to GitHub)

## Data

Our own data sits in `data/`, split by the sensor that took it. Data from other
groups sits in `outside_data/`, one folder per source. The exception is `data/lidar/`, where
12 of the 16 scans are from other groups, because Tasks 2c and 4a use two of them.
Code should build its paths from the repo folder (for example
`data/arducam/videos/rotation_25min/`), so the same code works on every laptop.

```
data/
├── arducam/                       one Arducam OV9782
│   ├── photos/                    on GitHub
│   │   ├── first_visit_720p(OUTDATED)/
│   │   ├── second_visit_800p/
│   │   └── bottom_to_floor/
│   └── videos/                    on OneDrive only
│       ├── rotation_25min/
│       ├── Synced_videos/
│       │   ├── NEW/               the 11 Dec synced pair for 3f
│       │   └── OLD(OUDATED)/      the 30 Nov pair, original and cropped
│       ├── ground_static_5min/
│       ├── balcony_static_4min/
│       ├── live_3e/               the live runs of Task 3e
│       └── short_clips/
├── lidar/                         Livox Mid-70, on GitHub
│   ├── 6th_floor_balcony/         ours
│   ├── t_2_c_lidar_raw_ys/        from Group 3, used in Task 2c
│   └── t_4_a_lidar_raw_mw/        from Group 1, used in Task 4a
└── stereo/
    └── long_stereo/               cameras 1.418 m apart, on GitHub
        ├── calibration/
        ├── calibration_rejected/
        └── sun_pairs/

outside_data/                      other groups, on OneDrive only
├── stereo_abdullah_qureshi/       short-baseline stereo (sun_side_view_10min, sun_ground_night, earth_old)
├── lidar_group1/                  Livox Mid-70 .las
├── lidar_yousef_sammour/          LiDAR .pcd
├── d455_group15/                  Intel RealSense D455 recordings (.db3)
├── d455_group6/                   D455 colour + depth stills
├── laser_group19/                 laser height readings (.xlsx)
├── laser_pointer/                 laser height readings (.txt)
└── artist_ground_truth/           the artist's 9 m / 8 min (.txt)
```

### Arducam photos (on GitHub)

| Folder | Taken | Size | Count | What it shows |
|---|---|---|---|---|
| `first_visit_720p(OUTDATED)` | 30 Nov, 12:08 to 12:57 | 1280x720 | 227 | Balcony sweeps, walking to the balcony, a fixed camera, ground views. Taken at 720 by mistake, so use it only for pixel and timing work or as Task 1 failure cases. |
| `second_visit_800p` | 30 Nov, 14:16 to 15:23 | 1280x800 | 160 | Ground looking up, the camera turned to many angles, balcony side views, close-ups cut off by the frame. Main Task 1 photos. |
| `bottom_to_floor` | 9 Dec, 13:20 | 1280x800 | 2 | The bottom of the Sun seen from the floor (automatic exposure). |

### Arducam videos (OneDrive only)

| Folder | Taken | Size | Length | Notes |
|---|---|---|---|---|
| `rotation_25min` | 9 Dec, 13:38:42 to 14:03:42 | 1280x800 | 25:00, 41,817 frames | Camera on the ground floor looking up at the Sun at an angle (not straight below), exposure -11, nobody touched it. A phone clock is in view for the first few seconds. For the 3b check between days, and 2b. Files `solo_ground_angled_25min.mp4` + `_times.csv` (recorded on its own, not synced). **Use the `_times.csv` for timing:** it holds the exact time of every frame. The mp4 header says 30.15 fps, but the real average is 27.9 fps. |
| `Synced_videos/NEW` | 11 Dec, 10:59:00 to 11:23:59 | 1280x800 | 25:00 each | **The synced pair, for 3b, 3c, 3d and 3f.** `synced_bottom_ground_floor_25min.mp4` (Jamie, ground floor, straight up, 44,952 frames, about 30 fps) and `synced_side_6th_floor_25min.mp4` (Muneeb, 6th-floor balcony, 43,222 frames), each with its `_times.csv`. Laptop clocks synced to internet time and recording started together: shared window 10:59:00.5 to 11:23:59.5 (1499 s, about 3 turns). Use the CSVs for time, not the mp4 headers. The Sun touches the left edge of the side view. |
| `Synced_videos/OLD(OUDATED)` | 30 Nov | 1280x720 | 575 s and 528 s | The older pair, kept as a backup. `synced_bottom_side(NOT_CROPPED)`: `Video from bottom.mp4` starts at 14:46:33 and `Video from side.mp4` at 14:47:23 (read from the filmed phone clocks), shared window 14:48:03 to 14:56:08 (485 s, only one turn). `synced_bottom_side(CROPPED)`: both cut to that window. |
| `ground_static_5min` | 30 Nov, 14:18 | 1280x720 | 325 s | Ground floor, straight up, still. For 2a and 2b. |
| `balcony_static_4min` | 30 Nov, 12:23 | 1280x720 | 235 s | 5th-floor balcony, Sun fully in view, still. For 2a and 2b. |
| `short_clips` | 30 Nov | 1280x720 | 0.4 to 12 s | Four short ground clips and one 2 s test clip. Extras only. |

### Long stereo (ours, on GitHub)

Two Arducams on a long pole, 9 Dec. Left camera = device 2, right camera = device 1.
Exposure fixed at -11 for everything. All images 1280x800.

| Folder | Contents |
|---|---|
| `calibration` | The 15 pairs the final calibration used, plus `stereo_calibration.npz` (load it with `numpy.load`), `cameras.txt` and `rectified_example.jpg`. `pair_16` is in the folder but was not used (the right camera did not see the board). Board: ChArUco shown on a monitor, squares 114.9 mm, markers 57.45 mm. Result: stereo RMS 0.464 px, baseline 1411.9 mm (tape measure: 1418 mm). |
| `calibration_rejected/bad_pairs` | Pairs removed from the calibration: `pair_00` (retaken) and pairs 04, 11, 14, 17 (their rows did not line up, the pole moved between the two photos). |
| `calibration_rejected/unused_pairs` | 26 extra pairs taken in scene mode. Tested and not used: they made the calibration worse. |
| `sun_pairs` | 181 pairs under the Sun, one per second for 3 minutes. Pole lying flat on the floor, cameras facing straight up. Sensor 37 mm above the floor (top of the camera frame 58 mm). |

Checks of this calibration, for the report: a point 2711 mm away by tape measured
Z = 2714 to 2716 mm, and 2810 mm by laser measured 2799 to 2804 mm (straight-line
distance). First-pass Sun result: bottom of the Sun about 21.6 m above the floor,
against 21.19 m from the laser readings on the Moodle forum.

### LiDAR (on GitHub)

`lidar/6th_floor_balcony/`: four Livox Mid-70 scans of the Sun from the 6th-floor
balcony, 10 Dec, taken by Jamie with two students from other groups (also posted on
the Moodle forum). Files `lidar_6th_floor_balcony_1210_1.lvx` to `_4.lvx`, 3.6 to
9.2 MB each. Open them in Livox Viewer 0.11 (Livox website, "Mid Downloads").
Not used in the report.

`lidar/t_2_c_lidar_raw_ys/`: five ground-floor scans from Group 3 (Yousef Sammour).
Task 2c uses `capture_20261209_122424.pcd` for the height.

`lidar/t_4_a_lidar_raw_mw/`: seven scans from Group 1 (Mathilda Weston).
Task 4a uses `lidar_floor6_02.las` for the diameter.

## Outside data (other groups, OneDrive only)

Shared by other groups, mostly on the Moodle "Ask a Question" forum
(https://moodle.ucl.ac.uk/mod/hsuforum/view.php?id=8524199), downloaded 7 and 13 Dec.
The brief asks, for any extra data we use: why we needed it, what it is, how we used
it, and whether it was worth it. Credit the group named here in the report.

| Folder | From | Contents | How to open | Useful for |
|---|---|---|---|---|
| `stereo_abdullah_qureshi/` | Abdullah Qureshi's group (OneDrive "Cam Share") | Short-baseline stereo, see the table below | `numpy.load` for the npz, OpenCV for the videos | Testing stereo code, 3b check (side video) |
| `lidar_group1/` | Group 1, Mathilda Weston (forum, 10 Dec) | 7 Livox Mid-70 scans: `lidar_floor6_01-02.las` (6th floor) and `lidar_floorG_01-05.las` (ground floor), 7.8 MB each | Python `laspy`, or CloudCompare | 2c height check, 4a sphere fit |
| `lidar_yousef_sammour/` | Group 3, Yousef Sammour (forum, 9 Dec) | 5 point clouds from the ground floor, `capture_20261209_*.pcd`, 1.6 to 1.9 MB each. Posted as ground truth for the height | Python `open3d`, or CloudCompare | 2c height check |
| `d455_group15/` | Group 15, Said Rustamzade (forum, 10 Dec) | `Side_View.db3` (5th-floor stairs) and `Corner_View.db3` (6th-floor stairs corner), 5 s D455 depth recordings, 66 and 71 MB | ROS 2 bag files (SQLite): `ros2 bag play`, or read the database in Python | Side-view depth (weak at this range) |
| `d455_group6/` | Group 6, Jacky Cai (OneDrive, 7 Dec) | Colour and 16-bit depth stills with `intrinsics.json`: `session_20261203` (3 pairs from directly below) and `session_20261204` (21 pairs). Their 12.6 GB side video (`rec_00_colour.avi`) was left out on purpose | OpenCV `imread(..., cv2.IMREAD_UNCHANGED)` for depth | 2c and 4a checks |
| `laser_group19/` | Group 19 (forum, 9 Dec) | `laser_height_readings.xlsx` | Excel or pandas | 2c second sensor |
| `laser_pointer/` | Anonymous (forum, readings 4 Dec) | `laser_readings.txt`: 5 readings floor to bottom of the Sun, mean 21.193 m | Text | 2c second sensor |
| `artist_ground_truth/` | The artist, via Natanael Dos Santos Mota (forum) | `artist_measurements.txt`: 9 m diameter, one turn every 8 min | Text | 3 and 4a checks |

Not downloaded: Abdullah Qureshi's Mid-70 LiDAR (SharePoint, 4 `.lvx`, 304 MB). It was
taken on 27 Nov, before the Sun was hung on 30 Nov, so it shows the old Earth globe.

### Abdullah Qureshi's stereo (`outside_data/stereo_abdullah_qureshi/`)

Each folder keeps their original sub-folder names and its own
`stereo_calibration.npz`. Their cameras were only 13 to 16 cm apart, which is too
short for a reliable height at 21 m, but fine for testing stereo code.

| Folder | Taken | Contents |
|---|---|---|
| `sun_side_view_10min` | 4 Dec, 14:39:44 | 6th-floor side view of the Sun, left and right video, 10 min, 17,740 frames, baseline 131.7 mm. The mp4 header says 39 fps, which is wrong: use `timestamps.csv` (about 29.6 fps). |
| `sun_ground_night` | 3 Dec, 20:34 | Ground floor at night, left and right video (15,786 frames, about 30.9 fps) and 23 snapshot pairs, baseline 155.9 mm. Their `timestamps.zip` (1.4 GB) was left out: it only zips the `timestamps.csv` that is included. |
| `earth_old` | 27 Nov | The old Earth globe: an 11 s stereo clip and 6 single-camera photos, baseline 155.5 mm. |

## Big data on OneDrive

The videos and `outside_data/` are too big for GitHub (it refuses any file
over 100 MB, and some of ours are 2 GB). They are on OneDrive with exactly the same
folder structure as here, in our shared OneDrive folder
["Computer Vision"](https://liveuclac-my.sharepoint.com/:f:/g/personal/ucabm94_ucl_ac_uk/IgBhI81A4-Z9SoOHb676MywSAVJ_p6YrdRlw0JPBe5OAhEY?e=eSvshJ).
Anyone with this link can view and download the files.

After cloning, these two folders do not exist yet. Git leaves out ignored folders,
so there are no placeholder files in them. Make them by downloading from OneDrive:

1. Download `data/arducam/videos/` from OneDrive and put it at
   `data/arducam/videos/` in the repo.
2. Download `outside_data/` from OneDrive and put it at `outside_data/` in the repo
   (next to `data/`).
3. Check one path, for example
   `data/arducam/videos/rotation_25min/solo_ground_angled_25min.mp4`.

`.gitignore` skips both folders, so they never get pushed to GitHub by accident.
Do not rename anything inside `data/` or `outside_data/`, because code paths depend
on these names. If you add new data, put our own captures in `data/` and anything
from another group in `outside_data/`, keep the same split (small files on GitHub,
files over 100 MB on OneDrive) and add a row to the tables above.
