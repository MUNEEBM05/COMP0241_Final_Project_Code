# 3f, step 4: the bottom view's rotation over the whole synced bottom video, compared with the 3b bottom marks
#
# Every frame goes through the bottom-view estimator (bottom_flow.py), in order and using only past frames (as in 3e),
# so each frame gets a spin rate, a swing speed and its processing time. As in 3c, adding up spin rate x time gives
# the angle turned, and a full turn is done when it reaches 360 degrees. The turns start at the 3b bottom feature's
# first mark, so the automatic and manual periods cover the same stretch of video.
#
# Run from the repo root in the Anaconda PowerShell Prompt (about 10 minutes):
#     python task3_rotation/optical_flow/period_3f.py
# Writes to task3_rotation/results/3f/:
#     3f_spin_synced_bottom.csv     every frame: time, clock, seconds per rotation, spin, swing, points, processing time
#     3f_turns_synced_bottom.csv    each turn: automatic period next to the 3b manual period
import csv
import sys
import time
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from bottom_flow import BottomSpinEstimator
from settings import REPO, SYNCED_BOTTOM_TIMES, SYNCED_BOTTOM_VIDEO
from sun_mask import find_sun

RESULTS = REPO / "task3_rotation" / "results" / "3f"
MARKS_3B = REPO / "task3_rotation" / "results" / "3b" / "3b_marks_synced_bottom_feature1.csv"
LIMIT = 1000 / 30   # ms allowed per frame at 30 fps

# Real time and clock of every frame, from the recorder's CSV
with open(SYNCED_BOTTOM_TIMES) as f:
    rows = list(csv.DictReader(f))
times = np.array([float(r["seconds"]) for r in rows])

# Find the Sun once, a minute in, as in 3c (initialisation, not timed)
cap = cv2.VideoCapture(str(SYNCED_BOTTOM_VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, 60))
ok, frame = cap.read()
centre, a, b, _ = find_sun(frame)
spin = BottomSpinEstimator(centre, a, b, frame.shape)
print(f"Sun centre ({centre[0]:.1f}, {centre[1]:.1f}) px, half-width {a:.1f} px, half-height {b:.1f} px")

# Every frame in order from the start: the estimator's work is timed (reading the file is not, as in 3d)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
n_frames = len(times)
period = np.full(n_frames, np.nan)
omega = np.full(n_frames, np.nan)
shift = np.full((n_frames, 2), np.nan)
points = np.zeros(n_frames, int)
ms = np.zeros(n_frames)
for i in range(n_frames):

    ok, frame = cap.read()
    if not ok:
        break
    tic = time.perf_counter()
    p, n = spin.update(frame, times[i])
    ms[i] = (time.perf_counter() - tic) * 1000
    if p is not None:
        period[i], omega[i], shift[i], points[i] = p, spin.omega, spin.shift, n
    if i % 3000 == 0:
        print(f"frame {i} of {n_frames}  ({times[i]:.0f} s)  last frame {ms[i]:.1f} ms")
cap.release()

# Save every frame's result (empty where the estimator had no answer yet)
with open(RESULTS / "3f_spin_synced_bottom.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "seconds", "clock", "period_s", "omega_rad_s", "swing_x_px_s", "swing_y_px_s", "points",
                "process_ms"])
    for i in range(n_frames):
        found = not np.isnan(period[i])
        w.writerow([i, f"{times[i]:.3f}", rows[i]["clock"],
                    f"{period[i]:.2f}" if found else "", f"{omega[i]:.6f}" if found else "",
                    f"{shift[i, 0]:.3f}" if found else "", f"{shift[i, 1]:.3f}" if found else "",
                    points[i], f"{ms[i]:.2f}"])

# Angle turned since the start: spin rate x time between frames, holding the last value where none was found
filled = np.abs(omega)
for i in range(1, n_frames):
    if np.isnan(filled[i]):
        filled[i] = filled[i - 1]
filled = np.nan_to_num(filled)
angle = np.concatenate([[0], np.cumsum(filled[1:] * np.diff(times))])

# Each turn from the 3b bottom marks: start at a mark, end when the angle has grown by 360 degrees
with open(MARKS_3B) as f:
    marks = list(csv.DictReader(f))
table = []
for k in range(1, len(marks)):
    start, manual = float(marks[k - 1]["seconds"]), float(marks[k]["period_s"])
    a0 = np.interp(start, times, angle)
    if a0 + 2 * np.pi > angle[-1]:
        break
    auto = np.interp(a0 + 2 * np.pi, angle, times) - start
    table.append([k, start, manual, auto, auto - manual])

# Save and print the turn-by-turn comparison
with open(RESULTS / "3f_turns_synced_bottom.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["turn", "start (s)", "manual 3b (s)", "automatic 3f (s)", "automatic minus manual (s)"])
    for r in table:
        w.writerow([r[0]] + [f"{v:.2f}" for v in r[1:]])
print("\nturn   start      manual 3b   automatic   difference")
for r in table:
    print(f"{r[0]:4d}   {r[1]:7.2f} s   {r[2]:7.2f} s   {r[3]:7.2f} s   {r[4]:+7.2f} s")

# Whole video: the period from the average spin rate, the turning direction, and the processing time per frame
found = ~np.isnan(omega)
print(f"\nwhole video: {2 * np.pi / np.mean(np.abs(omega[found])):.1f} s per rotation from the average spin rate "
      f"({found.sum()} of {n_frames} frames)")
print(f"turning clockwise on screen in {np.mean(omega[found] > 0) * 100:.1f} % of frames, "
      f"points per frame: median {int(np.median(points[found]))}, fewest {points[found].min()}")
print(f"processing time: mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms, 95 % under "
      f"{np.percentile(ms, 95):.1f} ms, slowest {ms.max():.1f} ms, {np.mean(ms < LIMIT) * 100:.1f} % under {LIMIT:.1f} ms")
print("saved", RESULTS / "3f_spin_synced_bottom.csv", "and", RESULTS / "3f_turns_synced_bottom.csv")