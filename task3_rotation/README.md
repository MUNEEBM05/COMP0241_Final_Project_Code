# Task 3: rotation cycle

This folder has the code and results for Task 3 of the report (Section 3), which measures how long
Helios takes to turn once. Most comments in the code call Helios "the Sun".

The period is timed by hand first (3b). It is then measured from the video with optical flow (3c), checked
against the frame rate (3d), run live from the camera (3e) and compared between two views (3f).

## Quick start (no videos needed)

Set up the environment as described in the [main README](../README.md). Run every command from the
**repo root**, not from this folder.

These five commands use the saved results in `results/`, so they work straight after cloning. Each one takes
a few seconds. Run the last two in this order.

```
python task3_rotation/manual_marking/summarise_3b.py
python task3_rotation/optical_flow/plot_3d.py
python task3_rotation/optical_flow/plot_3e.py
python task3_rotation/optical_flow/sync_check_3f.py
python task3_rotation/optical_flow/compare_3f.py
```

They remake the hand timings in Table 2, the numbers in Table 4, and Figures 14 and 15.

## Where each result in the report comes from

| Report | Script | Saved file in `results/` |
|---|---|---|
| Figure 13, arrows in both views (3a) | `figure_views_3f.py` | `3f/3f_two_views.png` |
| Table 2, by hand (3b) | `manual_period.py`, then `summarise_3b.py` | `3b/3b_summary.csv` |
| Table 2, side view automatic (3c) | `period_auto.py` | `3c/3c_turns_synced_side.csv` (middle crack rows) |
| Table 2, bottom view automatic (3f) | `period_3f.py` | `3f/3f_turns_synced_bottom.csv` |
| Outline and perspective checks (3a, 3c) | `check_3c.py` | `3c/3c_check_outline.csv` |
| Table 4, processing times (3d) | `timing_3d.py`, then `plot_3d.py` | `3d/3d_summary.csv` |
| Figure 14, live runs (3e) | `live_3e.py`, then `plot_3e.py` | `3e/3e_live_runs.png`, `3e/3e_summary.csv` |
| Live runs against the real period (3e) | `check_3e.py` | `3e/3e_check_summary.csv` |
| Figure 15, two views (3f) | `sync_check_3f.py`, then `compare_3f.py` | `3f/3f_spin_both_views.png`, `3f/3f_agreement.csv` |

Figure 20 (the marks timed by hand) was drawn by hand on two video frames, so no script makes it.

## What you need for the other scripts

- **Videos.** They are too big for GitHub. Download `data/arducam/videos/` from OneDrive as described in the
  [main README](../README.md#big-data-on-onedrive), and keep the folder names the same.
  The `_times.csv` file next to each video is needed too, as it holds the real time of every frame.
- **Camera calibration.** `data/stereo/long_stereo/calibration/stereo_calibration.npz` comes with the repo.
- **Helios mask.** `sun_mask.py` finds the outline with `Helios_Segmentation/seg_helios.py`, which also comes
  with the repo.

The video paths are set in `settings.py`. This command checks them, and every line should start with `True`:

```
python task3_rotation/settings.py
```

Running a script again **overwrites** its saved results. To get the committed ones back, use
`git restore task3_rotation/results`.

## Running each part

The times below are from our laptop.

### 3b: timing by hand

```
python task3_rotation/manual_marking/manual_period.py synced_side my_test
python task3_rotation/manual_marking/summarise_3b.py
```

The first command opens a video. Click on Helios to place the green line, then press `m` each time the same
mark crosses it. The first word is the video (`synced_side`, `synced_bottom` or `solo_ground`) and the second
is a name for the mark.

| Key | What it does |
|---|---|
| `SPACE` | play or pause |
| `d` / `a` | 1 frame forward / back |
| `l` / `j` | 10 s forward / back |
| `o` / `u` | 1 minute forward / back |
| `m` | mark this frame |
| `q` | save and quit |

**Use a new name such as `my_test`.** The names `feature1`, `feature2` and `feature3` hold the marks used in the
report, and pressing `q` replaces them even if nothing was marked. `summarise_3b.py` only reads
those report marks.

### 3c: automatic period

| Command | What it does | Time |
|---|---|---|
| `python task3_rotation/optical_flow/sun_mask.py` | Finds Helios in three frames, to check the outline | under a minute |
| `python task3_rotation/optical_flow/rotation_flow.py` | Tests the side view method on one minute of video | about a minute |
| `python task3_rotation/optical_flow/period_auto.py` | Runs it on the whole side video | 20 to 35 min |
| `python task3_rotation/optical_flow/check_3c.py` | Repeats it with other outlines, and without perspective | about 15 min |

**Why the code prints 443.3 s when the report says 451.7 s.** Both come from the same readings.
`period_auto.py` and `timing_3d.py` count every *frame* equally, which gives 443.3 s. The recording skipped frames
during one part of the video, so that part counts for too little. `compare_3f.py` counts every *second* equally,
which gives 451.7 s, and this is the value the report uses for the whole side video.

### 3d: processing time

```
python task3_rotation/optical_flow/timing_3d.py my_run
python task3_rotation/optical_flow/timing_3d.py my_run_show show
python task3_rotation/optical_flow/timing_3d.py my_run_whole whole
```

The first two use 5 minutes of the side video, with the display off and then on. The third uses the whole
video and takes about 15 minutes. Every frame prints a line such as `FPS: 30 / Processing time: 0.0166s`, and each
run is saved as `3d_timing_<name>.csv`.

`profile_3d.py` shows which step of the method takes the most time (about 1 minute).

`plot_3d.py` only draws the five runs listed at its top. To see a new run, add its name to `RUNS`.
The "before speed-up" run was made with an older version of the code, so it cannot be repeated with this one.

For fair times, run these in the Anaconda PowerShell Prompt with the laptop on its highest power setting.
The VS Code terminal added about 8 ms per frame.

### 3e: live from the camera

```
python task3_rotation/optical_flow/live_3e.py 1
python task3_rotation/optical_flow/live_3e.py 1 2 show
python task3_rotation/optical_flow/live_3e.py video 5
```

The first runs for 15 minutes on camera 1. If that is not the Arducam, try 0 or 2. The second runs for
2 minutes with the display on. The third needs no camera, as it plays 5 minutes of the saved side video as if it
were live.

With a camera, a preview opens first. Move the camera until Helios is inside the yellow box, click the window,
then press `SPACE` to start or `q` to quit. Every frame prints its processing time, the seconds per rotation
and the average of the last 25 s.

| Extra word | What it does |
|---|---|
| a number | minutes to run (15 if left out) |
| `show` | turns the display on |
| `norecord` | does not save the video |
| `nosun` | tests the camera and timing without Helios, so the rotation it prints means nothing |

Each run saves a new CSV in `results/3e/`, and camera runs also save a video in
`data/arducam/videos/live_3e/`. This script opens the camera through Windows (Media Foundation), so it needs a
Windows laptop.

`check_3e.py` tests the three live runs from 15 December against their own saved videos. It takes several minutes
and needs those videos.

**Phone clips of the live runs:** `live_run1_phone_clip_terminal_24s.mp4` and
`live_run2_phone_clip_live_window_43s.mp4`, in `data/arducam/videos/live_3e/`. They are in the submitted zip and on
OneDrive, not on GitHub.

### 3f: two synchronised views

Run these in order, as each one uses files from the ones before it.

| Command | What it does | Time |
|---|---|---|
| `python task3_rotation/optical_flow/bottom_check_3f.py` | Checks the outline in the bottom view | under a minute |
| `python task3_rotation/optical_flow/bottom_flow.py` | Tests the bottom view method on one minute of video | about a minute |
| `python task3_rotation/optical_flow/period_3f.py` | Runs it on the whole bottom video | about 10 min |
| `python task3_rotation/optical_flow/sync_check_3f.py` | Checks that the two laptop clocks agree, using the swing | seconds |
| `python task3_rotation/optical_flow/compare_3f.py` | Compares the two views | seconds |
| `python task3_rotation/optical_flow/figure_views_3f.py` | Draws the arrows in Figure 13 | under a minute |

`compare_3f.py` also needs the 3c result from `period_auto.py`. `sync_check_3f.py` reuses the saved side view swing in
`3f_swing_synced_side.csv`. Delete that file to measure it again from the video, which takes a few minutes.

## Other files

- `crop_synced_videos.py` cuts our first pair of synced videos (30 November) to the time they share. That pair was
  replaced by the 11 December one and is not used in the report.
- `results/3e/home_tests/` has the camera and timing tests done at home before the live runs.
- `results/3d/` has a few extra timing runs (`plugged`, `ext`, `vscode`, `show`) that are not in the report.
