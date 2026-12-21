# Task 1: extracting the AO as a binary mask

This folder has the code and results for Task 1 of the report (Section 1). Each photo is turned into a mask, where
the AO (Gaia or Helios) is white (255) and everything else is black (0).

There are two programs for this:

| Program | Used for | Needs training? |
|---|---|---|
| `Task 1/ao_segment_2.py` | The Task 1 results on the 355 test images, and on our Helios photos | Yes |
| [`Helios_Segmentation/seg_helios.py`](../Helios_Segmentation/seg_helios.py) | The Helios masks used in Tasks 2 and 3 | No |

`ao_segment_2.py` replaced version 1, which is kept in [`Task 1 (old)`](<../Task 1 (old)>).

## Quick start (no training needed)

Set up the environment as described in the [main README](../README.md). Run every command from the **repo root**,
not from this folder. Keep the quotes, because the folder name has a space in it.

These open the masks we already saved, on top of the photos:

```
python "Task 1/ao_segment_2.py" view --data Dataset_25/Dataset_25 --out "Task 1/results_new"
python "Task 1/ao_segment_2.py" view --data Helios_Segmentation/Helios --out "Task 1/results_sun"
python Helios_Segmentation/view_helios_masks.py Helios_Segmentation/Helios Helios_Segmentation/helios_masks
```

The first needs the module's test images in `Dataset_25/Dataset_25/`, with the folders `Easy`, `Medium` and `Hard`
inside, each holding `images/` and `masks/`.

In the first two, the predicted mask is red with a yellow outline, and the true mask (if there is one) is green.

| Key | What it does |
|---|---|
| `d` / `a` | next / previous image |
| `m` | change the view (overlay, side by side, mask only) |
| `g` | show or hide the true mask |
| `o` | sort by score, worst first |
| `s` | save a picture of the view |
| `q` | quit |

The third shows the photo, mask and overlay side by side. Use the left and right arrow keys to move, and `q` to quit.

## The methods in the report

| Report | Where it is |
|---|---|
| Method 1, YCrCb colour and ellipse (1a) | Inside `ao_segment_2.py`, as a step of the other methods |
| Method 2, three colour spaces (1a) | Inside `ao_segment_2.py`, used when Method 3 is unsure (glass and heavy haze) |
| Method 3, random forest (1a) | `ao_segment_2.py` with `--legacy` |
| Combined method (1b) | `ao_segment_2.py` with its normal settings |
| Mask used for the later tasks (1d) | `method_combined` in `seg_helios.py` |

## Running `ao_segment_2.py`

The times below are for a computer with 4 processor cores. The word after the script name picks what it does.

### 1. Train the model (about 25 minutes)

```
python "Task 1/ao_segment_2.py" train --data Dataset_25/Dataset_25 --model "Task 1/ao_rf.joblib"
```

This has to be done once before step 2. The model is over 100 MB, so it is not on GitHub.

### 2. Make masks (about 10 s per image)

```
python "Task 1/ao_segment_2.py" segment --data my_photos --model "Task 1/ao_rf.joblib" --out outputs/my_masks
```

Replace `my_photos` with any folder of images. For photos of Helios, add `--ao sun`. The model has only seen Gaia,
so this turns the orange of Helios into the blue it knows:

```
python "Task 1/ao_segment_2.py" segment --ao sun --data Helios_Segmentation/Helios --model "Task 1/ao_rf.joblib" --out outputs/helios
```

### 3. Score it fairly (about 1.8 hours)

```
python "Task 1/ao_segment_2.py" cv --data Dataset_25/Dataset_25 --out outputs/cv_combined
python "Task 1/ao_segment_2.py" cv --legacy --data Dataset_25/Dataset_25 --out outputs/cv_method3
```

The images are split into 5 groups, and each group is scored by a model that never saw it. The first command scores
the combined method (0.966 in the report). The second scores Method 3 (0.934) and takes about 10 minutes.

## Making the Helios masks for Tasks 2 and 3

This needs no training and takes about a second per photo:

```
python Helios_Segmentation/save_helios_masks.py Helios_Segmentation/Helios outputs/helios_masks combined
```

The last word is the method: `combined` (the one we use), `colour` or `geometry`. The saved copies are in
`Helios_Segmentation/helios_masks/`.

## Saved results

| Folder | What is in it |
|---|---|
| `results_new/` | All 355 test images, with a model trained on all of them |
| `results_sun/` | Our 160 Helios photos. They have no true masks, so there are no scores |
| `../Task 1 (old)/results_cv/` | The fair scores of Method 3 (`summary.txt`, mean IoU 0.934) |

Each results folder has `masks/` (the answer), `prob/` (how sure the forest is about each pixel) and `panels/` (the
steps side by side). `metrics.csv` has one row per image.

**Why `results_new/summary.txt` says 0.977 when the report says 0.966.** The model behind `results_new/` was trained on
the same images it is scored on, so 0.977 is too high. The report uses the fair score from `cv`.

## More detail

`AO segmentation (ao_segment.py) usage and model guide.pdf` explains every step and setting. It was written when the
script was called `ao_segment.py`, so use `ao_segment_2.py` in its commands, and `Dataset_25/Dataset_25` where it says
`Dataset_25`.
