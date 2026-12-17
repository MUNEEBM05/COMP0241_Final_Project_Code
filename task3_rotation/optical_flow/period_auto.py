# 3c: the rotation period worked out automatically over the whole synced side video, compared with 3b
#
# Every frame goes through the optical-flow spin estimator (rotation_flow.py), so each frame gets a spin rate.
# Adding up spin rate x time gives the angle turned; a full turn is done when the angle reaches 360 degrees.
# Each turn is started at the same moment as a 3b feature's first mark, so the automatic and manual periods cover
# the same stretch of video and can be compared one by one.
#
# Run from the repo root (takes about 20 minutes):
#     python task3_rotation/optical_flow/period_auto.py
# Writes to task3_rotation/results/3c/:
#     3c_spin_synced_side.csv     every frame: time, seconds per rotation, points used
#     3c_turns_synced_side.csv    each turn: automatic period next to the 3b manual period
#     3c_spin_synced_side.png     plot of the spin over the 25 minutes with the 3b turns
import csv
import sys
from bisect import bisect_left
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from rotation_flow import SpinEstimator
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from sun_mask import find_sun

RESULTS = REPO / "task3_rotation" / "results" / "3c"
MARKS_3B = REPO / "task3_rotation" / "results" / "3b"  # the 3b manual marks to compare with
FEATURES = {"feature1": "middle crack", "feature2": "top crack", "feature3": "bottom crack"}

# Camera matrix from our stereo calibration (9 Dec, left Arducam; both Arducams agree within about 2 %)
K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]

# Real time and clock of every frame, from the recorder's CSV
with open(SYNCED_SIDE_TIMES) as f:
    rows = list(csv.DictReader(f))
times = np.array([float(r["seconds"]) for r in rows])

# Find the Sun once, a minute in (the first frames are blurred by the video compression)
cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, 60))
ok, frame = cap.read()
centre, a, b, _ = find_sun(frame)
spin = SpinEstimator(centre, a, b, frame.shape, K)
print(f"Sun centre ({centre[0]:.1f}, {centre[1]:.1f}) px, half-width {a:.1f} px, half-height {b:.1f} px")

# Feed every frame in order from the start; keep each frame's seconds per rotation (empty while not yet available)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
period = np.full(len(times), np.nan)
points = np.zeros(len(times), int)
for i in range(len(times)):
    ok, frame = cap.read()
    if not ok:
        break
    p, n = spin.update(frame, times[i])
    if p is not None:
        period[i], points[i] = p, n
    if i % 3000 == 0:
        print(f"frame {i} of {len(times)}  ({times[i]:.0f} s)")
cap.release()

# Save every frame's result
with open(RESULTS / "3c_spin_synced_side.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "seconds", "clock", "period_s", "points"])
    for i in range(len(times)):
        w.writerow([i, f"{times[i]:.3f}", rows[i]["clock"], "" if np.isnan(period[i]) else f"{period[i]:.2f}",
                    points[i]])

# Angle turned since the start: spin rate x time between frames, holding the last value where none was found
omega = 2 * np.pi / period
filled = omega.copy()
for i in range(1, len(filled)):
    if np.isnan(filled[i]):
        filled[i] = filled[i - 1]
filled = np.nan_to_num(filled)
angle = np.concatenate([[0], np.cumsum(filled[1:] * np.diff(times))])


def auto_turns(start_time, count):
    """Periods of the next `count` full turns (360 degrees each) after start_time."""
    out, t_start = [], start_time
    for _ in range(count):
        a0 = np.interp(t_start, times, angle)
        t_end = np.interp(a0 + 2 * np.pi, angle, times)
        if a0 + 2 * np.pi > angle[-1]:
            break
        out.append(t_end - t_start)
        t_start = t_end
    return out


# For each 3b feature: start at its first mark and compare the automatic turns with its manual periods
table = []
for name, label in FEATURES.items():
    with open(MARKS_3B / f"3b_marks_synced_side_{name}.csv") as f:
        marks = list(csv.DictReader(f))
    manual = [float(m["period_s"]) for m in marks[1:]]
    auto = auto_turns(float(marks[0]["seconds"]), len(manual))
    for k, (m, au) in enumerate(zip(manual, auto)):
        table.append([label, k + 1, float(marks[k]["seconds"]), m, au, au - m])

# Save and print the turn-by-turn comparison
with open(RESULTS / "3c_turns_synced_side.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["3b feature", "turn", "start (s)", "manual 3b (s)", "automatic 3c (s)", "automatic minus manual (s)"])
    for r in table:
        w.writerow([r[0], r[1]] + [f"{v:.2f}" for v in r[2:]])
print("\nfeature        turn   manual 3b   automatic 3c   difference")
for r in table:
    print(f"{r[0]:14s} {r[1]:4d}   {r[3]:8.2f} s   {r[4]:9.2f} s   {r[5]:+7.2f} s")
diffs = np.array([r[5] for r in table])
print(f"\nautomatic minus manual over {len(diffs)} turns: mean {diffs.mean():+.2f} s, largest {np.abs(diffs).max():.2f} s")
valid = ~np.isnan(omega)
print(f"whole video: {2 * np.pi / np.mean(omega[valid]):.1f} s per rotation from the average spin rate")

# Plot: every frame's estimate (thin), a 25 s moving average (thick), and the 3b turns (flat lines)
smooth = np.convolve(filled, np.ones(750) / 750, mode="same")
plt.figure(figsize=(11, 4))
plt.plot(times, period, ",", color="0.75", label="every frame")
plt.plot(times[375:-375], 2 * np.pi / smooth[375:-375], color="C0", label="25 s moving average")
for k, r in enumerate(t for t in table if t[0] == "middle crack"):
    plt.hlines(r[3], r[2], r[2] + r[3], color="C3", lw=2, label="3b manual turns (middle crack)" if k == 0 else None)
plt.ylim(250, 750)
plt.xlabel("time in video (s)")
plt.ylabel("seconds per rotation")
plt.title("3c: rotation period from optical flow, synced side video (11 Dec)")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(RESULTS / "3c_spin_synced_side.png", dpi=150)
print("saved", RESULTS / "3c_spin_synced_side.csv", "and the turns CSV and plot")