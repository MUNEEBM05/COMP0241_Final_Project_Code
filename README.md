# COMP0241 Final Project

Group: Jamie, Sam and Muneeb.

## Setup

1. Clone this repo. The test set comes with it in `Dataset_25/Dataset_25/`
   (Easy, Medium and Hard, each with `images/` and `masks/`).
2. Use your COMP0241 lab environment (it already has everything). If you do not have one, make it once:
   `conda create -n comp0241 python=3.9`, then `conda activate comp0241` and `pip install -r requirements.txt`.
   In VS Code, pick that environment in the bottom-right Python version button.
   Run every script from the repo root, e.g. `python task3_rotation/manual_period.py feature1`.
3. Download the videos and the short-stereo data from OneDrive and put them in
   the repo as described in [Big data on OneDrive](#big-data-on-onedrive).
   Everything else (photos, long-stereo pairs, calibration) comes with the clone.

## Layout

- `Dataset_25/` the Task 1 test set from Moodle (do not edit)
- `Helios_Segmentation/` Sam's Task 1 code. Its `Helios/` folder is the same
  160 photos as `data/arducam/photos/second_visit_800p/`, and `helios_masks/`
  holds the masks her method predicted (results, not ground truth).
- `data/` all the Helios data we captured or were given (see below)
- `outputs/` results made by the scripts (not uploaded to GitHub)

## Data

All data sits in `data/`, split by the sensor that took it. Code should build
its paths from the repo folder (for example `data/arducam/videos/rotation_25min/`),
so the same code works on every laptop.

```
data/
├── arducam/                       one Arducam OV9782
│   ├── photos/                    on GitHub
│   │   ├── first_visit_720p(OUTDATED)/
│   │   ├── second_visit_800p/
│   │   └── bottom_to_floor/
│   └── videos/                    on OneDrive only
│       ├── rotation_25min/
│       ├── synced_bottom_side(NOT_CROPPED)/
│       ├── ground_static_5min/
│       ├── balcony_static_4min/
│       └── short_clips/
└── stereo/
    ├── long_stereo/               ours, cameras 1.418 m apart, on GitHub
    │   ├── calibration/
    │   ├── calibration_rejected/
    │   └── sun_pairs/
    └── short_stereo/              Abdullah Qureshi's group, on OneDrive only
        ├── sun_side_view_10min/
        ├── sun_ground_night/
        └── earth_old/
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
| `rotation_25min` | 9 Dec, 13:38:42 to 14:03:42 | 1280x800 | 25:00, 41,817 frames | Camera on the floor facing up, exposure -11, nobody touched it. A phone clock is in view for the first few seconds. For Task 3 (spin period) and 2b. **Use `video_20261209_133305_times.csv` for timing:** it holds the exact time of every frame. The mp4 header says 30.15 fps, but the real average is 27.9 fps. |
| `synced_bottom_side(NOT_CROPPED)` | 30 Nov | 1280x720 | 575 s and 528 s | The 3f pair. `Video from bottom.mp4` starts at 14:46:33 and `Video from side.mp4` at 14:47:23 (read from the filmed phone clocks). Their shared window without a phone in view is 14:48:01 to 14:56:08 (487 s): ground video t = 88 to 575 s, side video t = 38 to 525 s. Not cropped to that window yet. |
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

### Short stereo (Abdullah Qureshi's group, OneDrive only)

Shared by another group on their OneDrive (downloaded 7 Dec). Credit them in the
report if we use it. Each folder keeps their original sub-folder names and its own
`stereo_calibration.npz`. Their cameras were only 13 to 16 cm apart, which is too
short for a reliable height at 21 m, but fine for testing stereo code.

| Folder | Taken | Contents |
|---|---|---|
| `sun_side_view_10min` | 4 Dec, 14:39:44 | 6th-floor side view of the Sun, left and right video, 10 min, 17,740 frames, baseline 131.7 mm. The mp4 header says 39 fps, which is wrong: use `timestamps.csv` (about 29.6 fps). |
| `sun_ground_night` | 3 Dec, 20:34 | Ground floor at night, left and right video (15,786 frames, about 30.9 fps) and 23 snapshot pairs, baseline 155.9 mm. Their `timestamps.zip` (1.4 GB) was left out: it only zips the `timestamps.csv` that is included. |
| `earth_old` | 27 Nov | The old Earth globe: an 11 s stereo clip and 6 single-camera photos, baseline 155.5 mm. |

## Big data on OneDrive

The videos and the short-stereo data are too big for GitHub (it refuses any file
over 100 MB, and some of ours are 2 GB). They are on OneDrive with exactly the same
folder structure as here:

**OneDrive link: to be added.** For now it is Muneeb's shared OneDrive folder
"Computer Vision" (Jamie and Sam already have access).

After cloning, these two folders do not exist yet. Git leaves out ignored folders,
so there are no placeholder files in them. Make them by downloading from OneDrive:

1. Download `arducam/videos/` from OneDrive and put it at
   `data/arducam/videos/` in the repo.
2. Download `stereo/short_stereo/` from OneDrive and put it at
   `data/stereo/short_stereo/` in the repo.
3. Check one path, for example
   `data/arducam/videos/rotation_25min/video_20261209_133305.mp4`.

`.gitignore` skips both folders, so they never get pushed to GitHub by accident.
Do not rename anything inside `data/`, because code paths depend on these names.
If you add new data, keep the same split (photos on GitHub, files over 100 MB on
OneDrive) and add a row to the tables above.
