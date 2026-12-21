"""Folder settings for the ROC scripts. Everything is relative to the 'Task 1' folder
(the folder that holds ao_segment_2.py, ao_rf.joblib and roc_code/). Edit here if your folders differ."""
import os, sys
ROC_CODE = os.path.dirname(os.path.abspath(__file__))           # Task 1/roc_code
TASK1 = os.path.dirname(ROC_CODE)                               # Task 1
DATA = os.path.join(os.path.dirname(TASK1), "Dataset_25", "Dataset_25")                        # Dataset_25/{Easy,Medium,Hard}/{images,masks}
CV_MAPS = os.path.join(TASK1, "results_cv")                     # from: python ao_segment_2.py cv --data Dataset_25 --out results_cv
ROC_RESULTS = os.path.join(TASK1, "roc_results")                # from: roc_curves.py (Methods 1-3)
POOL = os.path.join(TASK1, "combined_pool")                     # from: combined_pool.py
COMBINED_RESULTS = os.path.join(TASK1, "combined_results")      # from: combined_analysis.py / combined_plots.py
MODEL = os.path.join(TASK1, "ao_rf.joblib")                     # trained model (only for combined_show.py)
SUN_PHOTO = os.path.join(TASK1, "sun_photo.jpg")                # captured Sun photo (only for combined_show.py)
for p in (TASK1, ROC_CODE):
    if p not in sys.path: sys.path.insert(0, p)
