"""Train the model used by fig_1b_steps.py: the normal model, but with frame 134 left out of training
(in Easy, Medium and Hard), so the figure shows Hard/000134 as an unseen image.
Run from the figure_scripts folder:  python make_model_without_134.py      (about 25 min)
Writes ao_rf_without_134.joblib here."""
import os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
TASK1 = os.path.dirname(HERE)
SRC = os.path.join(os.path.dirname(TASK1), "Dataset_25", "Dataset_25")
DST = os.path.join(HERE, "Dataset_25_without_134")
if not os.path.isdir(DST):
    for split in ("Easy", "Medium", "Hard"):
        for sub in ("images", "masks"):
            s, d = os.path.join(SRC, split, sub), os.path.join(DST, split, sub)
            if not os.path.isdir(s): continue
            os.makedirs(d, exist_ok=True)
            for f in os.listdir(s):
                if os.path.splitext(f)[0] != "000134":
                    shutil.copy2(os.path.join(s, f), os.path.join(d, f))
subprocess.check_call([sys.executable, os.path.join(TASK1, "ao_segment_2.py"), "train", "--data", DST,
                       "--model", os.path.join(HERE, "ao_rf_without_134.joblib")])
print("done: ao_rf_without_134.joblib")
