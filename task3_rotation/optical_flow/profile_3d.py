# 3d, step 2: where does each frame's processing time go? Times every stage inside SpinEstimator.update()
#
# Wraps the OpenCV functions that update() calls with a stopwatch, then feeds 1 minute of the synced side video
# (600-660 s, as in timing_3d.py) through the estimator. rotation_flow.py itself is not changed.
#
# Run from the repo root (about 1 minute):
#     python task3_rotation/optical_flow/profile_3d.py
import csv
import sys
import time
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from rotation_flow import SpinEstimator
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from sun_mask import find_sun

START, STOP = 600, 660   # one minute of the same steady stretch as timing_3d.py

# Stopwatch totals for the current frame, one entry per stage
stage_time = {}


def timed(name, function):
    """Return a copy of an OpenCV function that adds its run time to stage_time[name]."""

    def wrapper(*args, **kwargs):
        tic = time.perf_counter()
        out = function(*args, **kwargs)
        stage_time[name] = stage_time.get(name, 0) + time.perf_counter() - tic
        return out

    return wrapper


# Camera matrix, frame times and the Sun, exactly as in timing_3d.py
K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]
with open(SYNCED_SIDE_TIMES) as f:
    times = [float(r["seconds"]) for r in csv.DictReader(f)]
start, stop = bisect_left(times, START), bisect_left(times, STOP)

cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, 60))
ok, frame = cap.read()
centre, a, b, _ = find_sun(frame)
spin = SpinEstimator(centre, a, b, frame.shape, K)

# From here on, every OpenCV call inside update() is timed (tracking runs twice per frame: forward, then back)
cv2.cvtColor = timed("1 grey", cv2.cvtColor)
cv2.GaussianBlur = timed("2 blur", cv2.GaussianBlur)
cv2.goodFeaturesToTrack = timed("3 find corners", cv2.goodFeaturesToTrack)
cv2.calcOpticalFlowPyrLK = timed("4 track forward + back", cv2.calcOpticalFlowPyrLK)

# Every frame in order: time the whole update(), and keep each stage's time for that frame
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
rows = []
for i in range(start, stop):

    if i > start:
        ok, frame = cap.read()

    stage_time.clear()
    tic = time.perf_counter()
    spin.update(frame, times[i])
    total = time.perf_counter() - tic

    stage_time["5 sphere fit + rest"] = total - sum(stage_time.values())
    stage_time["total"] = total
    rows.append(dict(stage_time))
cap.release()

# Table: each stage's mean, median and slow-frame (95 %) time, and its share of the total
print(f"{len(rows)} frames, {START}-{STOP} s of the synced side video\n")
print(f"{'stage':24s} {'mean':>8s} {'median':>8s} {'95 %':>8s} {'share':>7s}")
mean_total = np.mean([r["total"] for r in rows])
for name in ["1 grey", "2 blur", "3 find corners", "4 track forward + back", "5 sphere fit + rest", "total"]:
    ms = np.array([r.get(name, 0) for r in rows]) * 1000
    print(f"{name:24s} {ms.mean():6.1f} ms {np.median(ms):6.1f} ms {np.percentile(ms, 95):6.1f} ms "
          f"{ms.mean() / mean_total / 10:6.0f} %")
