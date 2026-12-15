# 3d: is the optical-flow spin estimator faster than the video's frame rate? (pre-recorded video)
#
# Feeds the synced side video through SpinEstimator, one frame at a time, exactly as in 3c.
# The estimator's work and reading each frame from the file are timed separately; printing is not timed.
# Prints  FPS: <video frame rate> / Processing time: <seconds>  for every frame, as in the brief, then a summary
# and the rotation period (seconds per rotation) over the frames used.
#
# Run from the repo root in the Anaconda PowerShell Prompt (VS Code's terminal slows it down), with a short label:
#     python task3_rotation/optical_flow/timing_3d.py crop              # 5 minutes (600-900 s), display off
#     python task3_rotation/optical_flow/timing_3d.py whole whole       # the whole 25-min video, display off
#     python task3_rotation/optical_flow/timing_3d.py show show         # 5 minutes with the display on
# Writes task3_rotation/results/3d/3d_timing_<label>.csv (every frame: time, read time, processing time, period)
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

START, STOP = 600, 900   # seconds of video used: 5 minutes of steady recording (no slow patch)
CAMERA_FPS = 30          # the Arducam records at 30 fps, so each frame must take under 1/30 s = 33.3 ms

# A short name for this run (used in the CSV name), then optional words: "whole" = the whole video,
# "show" = draw on every frame and show it (the brief asks for a comparison with the visualisation on)
if len(sys.argv) < 2 or not set(sys.argv[2:]) <= {"whole", "show"}:
    sys.exit("Use: python task3_rotation/optical_flow/timing_3d.py <label> [whole] [show]")
label = sys.argv[1]
WHOLE = "whole" in sys.argv[2:]
SHOW = "show" in sys.argv[2:]
RESULTS = REPO / "task3_rotation" / "results" / "3d"
RESULTS.mkdir(exist_ok=True)

# Camera matrix from our stereo calibration (9 Dec, left Arducam), as in 3c
K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]

# Real time of every frame, from the recorder's CSV, and the frames used
with open(SYNCED_SIDE_TIMES) as f:
    times = [float(r["seconds"]) for r in csv.DictReader(f)]
if WHOLE:
    start, stop = 0, len(times)
else:
    start, stop = bisect_left(times, START), bisect_left(times, STOP)

# The frame rate actually reached by the recorder over these frames (a little under 30)
video_fps = (stop - start - 1) / (times[stop - 1] - times[start])
budget = 1 / CAMERA_FPS

# Find the Sun once, on the same frame as 3c (60 s in), so both runs use the same Sun outline
cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, 60))
ok, frame = cap.read()
centre, a, b, _ = find_sun(frame)
spin = SpinEstimator(centre, a, b, frame.shape, K)

# Jump to the first frame used
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
ok, frame = cap.read()

# Every frame in order: read it (timed), process it (timed apart; with "show", drawing and showing count too)
rows = []
for i in range(start, stop):

    tic = time.perf_counter()
    if i > start:
        ok, frame = cap.read()
    if not ok:
        break
    read_time = time.perf_counter() - tic

    tic = time.perf_counter()
    period, n = spin.update(frame, times[i])
    if SHOW:
        cv2.ellipse(frame, (int(centre[0]), int(centre[1])), (int(a), int(b)), 0, 0, 360, (0, 255, 0), 2)
        text = "warming up" if period is None else f"{period:.0f} s per rotation ({n} points)"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("3d with the display on (q = stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    process_time = time.perf_counter() - tic

    print(f"FPS: {CAMERA_FPS} / Processing time: {process_time:.4f}s")
    rows.append([i, times[i], read_time, process_time, period, n])
cap.release()
cv2.destroyAllWindows()

# Save every frame
with open(RESULTS / f"3d_timing_{label}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "seconds", "read_ms", "process_ms", "period_s", "points"])
    for i, t, r, p, per, n in rows:
        w.writerow([i, f"{t:.3f}", f"{r * 1000:.2f}", f"{p * 1000:.2f}", "" if per is None else f"{per:.2f}", n])

# Summary of the processing times against the time allowed per frame
ms = np.array([r[3] for r in rows]) * 1000
read_ms = np.array([r[2] for r in rows]) * 1000
print(f"\n{label}: {len(ms)} frames ({rows[0][1]:.0f}-{rows[-1][1]:.0f} s), display {'on' if SHOW else 'off'}, "
      f"camera {CAMERA_FPS} fps (recorded {video_fps:.1f}), so {budget * 1000:.1f} ms allowed per frame")
print(f"processing time: mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms, "
      f"95 % of frames under {np.percentile(ms, 95):.1f} ms, slowest {ms.max():.1f} ms")
print(f"frames faster than the frame rate: {np.mean(ms < budget * 1000) * 100:.1f} %")
total = read_ms + ms
print(f"reading the video: mean {read_ms.mean():.1f} ms per frame")
print(f"reading + processing: mean {total.mean():.1f} ms, under {budget * 1000:.1f} ms for "
      f"{np.mean(total < budget * 1000) * 100:.1f} % of frames")

# The rotation estimate: the average spin rate over the frames used, turned into seconds per rotation
periods = np.array([r[4] for r in rows if r[4] is not None])
print(f"rotation period over these frames: {2 * np.pi / np.mean(2 * np.pi / periods):.1f} s per rotation")

# Same answer as 3c? Compare each frame's seconds per rotation with the 3c run's, after the first second
# (the estimator needs 1 s of frames behind it, and 3c had them from earlier in the video)
with open(REPO / "task3_rotation" / "results" / "3c" / "3c_spin_synced_side.csv") as f:
    old = {int(r["frame"]): r["period_s"] for r in csv.DictReader(f)}
diffs = np.array([abs(per - float(old[i])) for i, t, r, p, per, n in rows
                  if per is not None and old[i] and t >= rows[0][1] + 1])
print(f"vs 3c on the same frames: {len(diffs)} compared, median difference {np.median(diffs):.2f} s, "
      f"largest {diffs.max():.2f} s per rotation")
print("saved", RESULTS / f"3d_timing_{label}.csv")
