# Task 1: extracting the AO as a binary mask

This folder has the code and results for Task 1 of the report (Section 1). Each photo is turned into a mask, where
the AO (Gaia or Helios) is white (255) and everything else is black (0).

## What is in this folder

| File or folder | What it is |
|---|---|
| `methods/` | Methods 1 and 2 (1a). No training needed |
| `ao_segment_2.py` | Method 3 (1a) and the combined method (1b). Needs training |
| `roc_code/` | ROC curves (1c) and the parameter search (1d) |
| `figure_scripts/` | Scripts that draw the report figures, with the finished figures |
| `cv_scores/` | The fair scores of the combined method (mean IoU 0.966) |
| `results_new/`, `results_sun/` | Saved masks for the test images and for our Helios photos |

The Helios masks used in Tasks 2 and 3 come from a different program,
[`Helios_Segmentation/seg_helios.py`](../Helios_Segmentation/seg_helios.py), which needs no training.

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
| Method 1, YCrCb colour and ellipse (1a) | `methods/method1_ycrcb_ellipse.py` |
| Method 2, three colour spaces (1a) | `methods/method2_colour_spaces.py` |
| Method 3, random forest (1a) | `ao_segment_2.py` with `--legacy` |
| Combined method (1b) | `ao_segment_2.py` with its normal settings |
| ROC curves (1c) | `roc_code/roc_curves.py` and `roc_code/combined_method/` |
| Parameter search and heat map (1d) | `roc_code/combined_method/` |
| Mask used for the later tasks (1d) | `method_combined` in `seg_helios.py` |

## Running Methods 1 and 2

```
python "Task 1/methods/method1_ycrcb_ellipse.py" --data Dataset_25/Dataset_25 --out outputs/method1
python "Task 1/methods/method2_colour_spaces.py" --data Dataset_25/Dataset_25 --out outputs/method2
```

Each one saves the masks, a picture of the steps and the scores (`metrics.csv`). For photos of Helios, add `--ao sun`.

## Running Method 3 and the combined method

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

## ROC curves and parameter search (1c and 1d)

This takes several hours in total, because every method runs on all 355 images at many settings. Run the commands in
this order:

```
python "Task 1/ao_segment_2.py" cv --legacy --data Dataset_25/Dataset_25 --out "Task 1/results_cv_m3"
python "Task 1/ao_segment_2.py" cv --data Dataset_25/Dataset_25 --out "Task 1/results_cv"
python "Task 1/roc_code/roc_curves.py" --data Dataset_25/Dataset_25 --rf-prob "Task 1/results_cv_m3" --out "Task 1/roc_results"
python "Task 1/roc_code/combined_method/combined_pool.py"
python "Task 1/roc_code/combined_method/combined_analysis.py"
python "Task 1/roc_code/combined_method/combined_plots.py"
```

The first three give the curves for Methods 1 to 3. The last three give the curve for the combined method and the heat
map, which are saved in `Task 1/combined_results/`. For a quick check, add `--step 3` to `roc_curves.py` to use every
third image. `roc_code/ROC_usage_guide.pdf` explains each step.

## Report figures

The finished figures are already in `figure_scripts/`. To draw one again, run its script from inside that folder:

```
cd "Task 1/figure_scripts"
python fig_1d_heatmap.py
```

| Script | Figure |
|---|---|
| `fig_1a_history.py` | Early methods (Figure 1) |
| `fig_1a_pipelines.py` | Steps of each method (Figure 2) |
| `fig_1_all_methods.py` | Results of each method (Figure 3) |
| `fig_1d_heatmap.py` | Parameter search (Figure 5) |

The scores in `fig_1a_history.py` and `fig_1d_heatmap.py` are typed in from our run, so these scripts only draw them.
`roc_code/make_report_figure.py` draws Figure 4. It needs the results of the ROC steps above, and its false positive
rates for the combined method are also typed in from our run.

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
| `cv_scores/` | The fair scores of the combined method (`summary.txt`, mean IoU 0.966) |

Both results folders have `masks/` (the answer), `prob/` (how sure the forest is about each pixel) and `panels/` (the
steps side by side). `metrics.csv` has one row per image.

**Why `results_new/summary.txt` says 0.977 when the report says 0.966.** The model behind `results_new/` was trained on
the same images it is scored on, so 0.977 is too high. The report uses the fair score in `cv_scores/`.

## More detail

- `Task1_overview.pdf` is a short summary of this folder.
- `AO_segmentation_usage_and_model_guide.pdf` explains every step and setting of Method 3 and the combined method.
- `roc_code/ROC_usage_guide.pdf` explains the ROC curves and the parameter search.

The PDFs give commands to run from inside the `Task 1` folder, with `Dataset_25` in it. In this repo, use the commands on
this page instead. They also mention `ao_rf.joblib`, the trained model, which is too big for GitHub.
