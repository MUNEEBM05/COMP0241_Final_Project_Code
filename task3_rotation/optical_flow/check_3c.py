# 3c, check: how much does the side view's period depend on where the Sun's outline is placed, and on the model?
#
# The spin estimator (rotation_flow.py) needs the outline once, at the start. Here the whole side video is tracked
# once, and the same tracked points are fitted several times, each time with one thing changed:
#   - the outline found at other moments of the video (60 s is the one 3c uses)
#   - the 60 s outline moved 5 px to the left or right
#   - a flat model instead of the camera model: the Sun seen from very far away, so without perspective
# Only the fit changes, never the points, so every difference in the period comes from that one change.
#
# Run from the repo root (takes about 15 minutes):
#     python task3_rotation/optical_flow/check_3c.py
# Writes task3_rotation/results/3c/3c_check_outline.csv
import csv
import sys
from bisect import bisect_left
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from rotation_flow import FB_LIMIT, LOOK_BACK, MAX_POINTS, SpinEstimator
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from sun_mask import find_sun

RESULTS = REPO / "task3_rotation" / "results"
OUTLINE_TIMES = (60, 600, 1200)   # seconds into the video where the outline is found
MOVE = 5                          # px the 60 s outline is moved sideways


class FlatModel(SpinEstimator):
    """The same estimator without perspective: a point moves sideways by spin x its depth in front of the centre."""

    def __init__(self, centre, a, b, frame_shape, K):
        super().__init__(centre, a, b, frame_shape, K)
        self.centre, self.a, self.b = centre, a, b

    def predicted_dx(self, u, v):
        inside = 1 - ((u - self.centre[0]) / self.a) ** 2 - ((v - self.centre[1]) / self.b) ** 2
        return -self.a * np.sqrt(np.clip(inside, 0, None)), inside > 0


def fit(model, points, dx, dt):
    """The spin rate (rad/s) for tracked points, fitted exactly as in rotation_flow.py."""
    du, hits = model.predicted_dx(*points)
    du, dx = du[hits], dx[hits]
    if len(dx) < 10:
        return np.nan
    design = np.column_stack([dt * du, np.ones_like(du)])
    keep = np.ones(len(dx), bool)
    for _ in range(3):
        fitted, *_ = np.linalg.lstsq(design[keep], dx[keep], rcond=None)
        residual = np.abs(dx - design @ fitted)
        keep = residual < 3 * np.median(residual[keep]) + 1e-6
    return abs(fitted[0])


def track(grey_old, grey_new, inner, offset):
    """Corner points followed from the older to the newer frame and back, as in rotation_flow.py."""
    p0 = cv2.goodFeaturesToTrack(grey_old, MAX_POINTS, 0.01, 7, mask=inner)
    if p0 is None or len(p0) < 10:
        return None, None
    p1, ok1, _ = cv2.calcOpticalFlowPyrLK(grey_old, grey_new, p0, None, winSize=(21, 21), maxLevel=2)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(grey_new, grey_old, p1, None, winSize=(21, 21), maxLevel=2)
    good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < FB_LIMIT)
    p0, p1 = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)
    middle = (p0 + p1) / 2 + offset
    return (middle[:, 0], middle[:, 1]), p1[:, 0] - p0[:, 0]


# Camera matrix, real frame times and the hand marks of the middle crack (3b)
K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]
with open(SYNCED_SIDE_TIMES) as f:
    times = np.array([float(r["seconds"]) for r in csv.DictReader(f)])
with open(RESULTS / "3b" / "3b_marks_synced_side_feature1.csv") as f:
    marks = [float(r["seconds"]) for r in csv.DictReader(f)]
by_hand = np.diff(marks)

# The outline at each chosen moment
cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
outlines = {}
for moment in OUTLINE_TIMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, moment))
    ok, frame = cap.read()
    (cx, cy), a, b, _ = find_sun(frame)
    outlines[moment] = ((cx, cy), a, b)
    print(f"outline at {moment:4d} s: centre ({cx:.1f}, {cy:.1f}) px, half-width {a:.1f} px, half-height {b:.1f} px")

# The versions to compare. The first one is 3c itself
shape = frame.shape
(cx, cy), a, b = outlines[OUTLINE_TIMES[0]]
base = SpinEstimator((cx, cy), a, b, shape, K)
models = {"outline at 60 s (used in 3c)": base}
for moment in OUTLINE_TIMES[1:]:
    models[f"outline at {moment} s"] = SpinEstimator(*outlines[moment], shape, K)
models[f"60 s outline, {MOVE} px left"] = SpinEstimator((cx - MOVE, cy), a, b, shape, K)
models[f"60 s outline, {MOVE} px right"] = SpinEstimator((cx + MOVE, cy), a, b, shape, K)
models["60 s outline, flat model"] = FlatModel((cx, cy), a, b, shape, K)

# Go through the video once: track the points, then fit them with every version
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
spin = np.full((len(models), len(times)), np.nan)
past = deque()
for i, t in enumerate(times):
    ok, frame = cap.read()
    if not ok:
        break
    grey = cv2.GaussianBlur(cv2.cvtColor(frame[base.box], cv2.COLOR_BGR2GRAY), (5, 5), 0)
    past.append((t, grey))
    while len(past) > 1 and t - past[1][0] >= LOOK_BACK:
        past.popleft()
    dt = t - past[0][0]
    if dt >= 0.5 * LOOK_BACK:
        points, dx = track(past[0][1], grey, base.inner, base.offset)
        if points is not None:
            spin[:, i] = [fit(model, points, dx, dt) for model in models.values()]
    if i % 3000 == 0:
        print(f"frame {i} of {len(times)}", flush=True)
cap.release()

# Turns from the angle added up, exactly as in 3c: they start at the middle crack's first hand mark
table = []
for name, omega in zip(models, spin):
    for i in range(1, len(omega)):
        if np.isnan(omega[i]):
            omega[i] = omega[i - 1]
    omega = np.nan_to_num(omega)
    angle = np.concatenate([[0], np.cumsum(omega[1:] * np.diff(times))])
    start, turns = marks[0], []
    for _ in by_hand:
        end = np.interp(np.interp(start, times, angle) + 2 * np.pi, angle, times)
        turns.append(end - start)
        start = end
    whole = 2 * np.pi * (times[-1] - times[0]) / angle[-1]
    table.append([name] + turns + [whole, 100 * (whole / table[0][4] - 1) if table else 0.0])

# Save and print
header = ["version"] + [f"turn {k} (s)" for k in (1, 2, 3)] + ["whole video (s)", "against 3c (%)"]
with open(RESULTS / "3c" / "3c_check_outline.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerow(["by hand (middle crack)"] + [f"{v:.1f}" for v in by_hand] + ["", ""])
    w.writerows([[r[0]] + [f"{v:.1f}" for v in r[1:]] for r in table])
print("\n" + " " * 30 + "turn 1  turn 2  turn 3   whole video   against 3c")
print(f"{'by hand (middle crack)':30s}" + "".join(f"{v:6.1f}  " for v in by_hand))
for r in table:
    print(f"{r[0]:30s}" + "".join(f"{v:6.1f}  " for v in r[1:4]) + f"{r[4]:9.1f} s  {r[5]:+9.1f} %")
print("saved", RESULTS / "3c" / "3c_check_outline.csv")
