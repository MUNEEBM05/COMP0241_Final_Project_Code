# 3e: the Sun's spin in real time from live video, one reading per frame, using only frames already seen
#
# Same estimator as 3c/3d (rotation_flow.py). Every frame is time-stamped when it is read, processed, and printed as
#     FPS: <frames per second reached> / Processing time: <s> / <s per rotation> (25 s average <s>)
# The 25 s average uses only the last 25 s of readings, so it smooths the ~24 s wobble without any future frame.
#
# Run from the repo root in the Anaconda PowerShell Prompt (VS Code's terminal slows it down):
#     python task3_rotation/optical_flow/live_3e.py 1               # Arducam at index 1, 15 min, records the video
#     python task3_rotation/optical_flow/live_3e.py 1 2 show        # 2 min with the display on
#     python task3_rotation/optical_flow/live_3e.py video 5         # home test: the saved side video played as if
#                                                                   # live (from 600 s, frames dropped if behind)
# Optional words: a number = minutes (default 15), "show" = display on, "norecord" = do not save the video,
# "nosun" = home test of the camera and timing only: no Sun search, a fixed Sun-sized circle in the middle is used
#     python task3_rotation/optical_flow/live_3e.py 1 2 nosun      # e.g. at home, camera pointed at the room
# With the camera, a preview opens first: aim at the Sun, then press SPACE to start (q quits).
# Writes task3_rotation/results/3e/3e_<camera|video>_<date>_<time>.csv (every frame) and, with the camera,
# the video to data/arducam/videos/live_3e/ (videos are not committed, they go to OneDrive)
import csv
import os
import queue
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from rotation_flow import SpinEstimator  # noqa: E402
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO  # noqa: E402
from sun_mask import find_sun  # noqa: E402

W, H = 1280, 800        # Arducam size used for all our videos
EXPOSURE = -11          # fixed exposure, as in record_video.py, so the Sun looks the same as in our videos
LIMIT = 1 / 30          # s allowed per frame at 30 fps
AVERAGE = 25            # s of past readings in the running average (one ~24 s wobble)
VIDEO_START = 600       # s into the saved side video where the home test starts (steady recording)
EDGE_MARGIN = 50        # px: the Sun must be at least this far from every frame edge, or its outline is less reliable

# Command line: the input (a camera index, or "video"), then optional minutes, "show" and "norecord"
if len(sys.argv) < 2:
    sys.exit("Use: python task3_rotation/optical_flow/live_3e.py <camera index | video> [minutes] [show] [norecord]")
source = sys.argv[1]
extras = sys.argv[2:]
LIVE = source != "video"
SHOW = "show" in extras
RECORD = LIVE and "norecord" not in extras
NOSUN = "nosun" in extras
minutes = [float(x) for x in extras if x.replace(".", "", 1).isdigit()]
duration = 60 * (minutes[0] if minutes else 15)

# Camera matrix from our stereo calibration (9 Dec, left Arducam), as in 3c and 3d
K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]

# Output files, named by input and start time
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS = REPO / "task3_rotation" / "results" / "3e"
RESULTS.mkdir(parents=True, exist_ok=True)
csv_path = RESULTS / f"3e_{'camera' if LIVE else 'video'}_{stamp}.csv"


def open_camera(index):
    """Open the Arducam at 1280x800 with a fixed exposure, exactly as record_video.py does."""

    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)

    # Warm up, then fix the exposure once the camera streams
    for _ in range(10):
        cap.read()
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
    ok, frame = cap.read()
    if not ok:
        sys.exit(f"Camera {index} gives no images. Check the index (try 0, 1 or 2) and the cable.")
    if frame.shape[1] != W or frame.shape[0] != H:
        sys.exit(f"Camera {index} gives {frame.shape[1]}x{frame.shape[0]}, not {W}x{H}. Is it the Arducam?")
    return cap


def too_close_to_edge(centre, a, b):
    """True if the Sun's outline comes within EDGE_MARGIN px of any frame edge."""
    return (centre[0] - a < EDGE_MARGIN or centre[1] - b < EDGE_MARGIN or centre[0] + a > W - EDGE_MARGIN
            or centre[1] + b > H - EDGE_MARGIN)


# Input: the live camera (aim with a preview, SPACE starts), or the saved video from VIDEO_START
if LIVE:
    cap = open_camera(int(source))
    print("Aim the camera at the Sun with the Sun in the MIDDLE of the picture, click the preview window, "
          "then press SPACE to start (q quits).")
    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        small = cv2.resize(frame, (640, 400))
        cv2.rectangle(small, (EDGE_MARGIN // 2, EDGE_MARGIN // 2), (640 - EDGE_MARGIN // 2, 400 - EDGE_MARGIN // 2),
                      (0, 255, 255), 1)
        cv2.putText(small, "Sun inside the yellow box, SPACE = start", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2)
        cv2.imshow("3e preview", small)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            sys.exit("Quit before starting, nothing saved.")
        if key != ord(" "):
            continue

        # SPACE: find the Sun (initialisation), and only start if it is well inside the picture
        if NOSUN:
            centre, a, b = (W / 2, H / 2), 270.0, 245.0
            print("Home test (nosun): no Sun search, a fixed Sun-sized circle in the middle is tracked instead. "
                  "The periods printed mean nothing, only the camera and the timing are being tested.")
            break
        centre, a, b, _ = find_sun(frame)
        if too_close_to_edge(centre, a, b):
            print(f"The Sun is within {EDGE_MARGIN} px of the frame edge (centre ({centre[0]:.0f}, {centre[1]:.0f}), "
                  f"half-width {a:.0f}, half-height {b:.0f}). Re-aim so it sits in the middle, then press SPACE again.")
            continue
        break
    cv2.destroyAllWindows()
else:
    with open(SYNCED_SIDE_TIMES) as f:
        video_times = [float(r["seconds"]) for r in csv.DictReader(f)]
    cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
    next_index = int(np.searchsorted(video_times, VIDEO_START))
    cap.set(cv2.CAP_PROP_POS_FRAMES, next_index)
    ok, frame = cap.read()
    next_index += 1

    # Initialisation for the video test: find the Sun once on the first frame (the saved video cannot be re-aimed)
    centre, a, b, _ = find_sun(frame)
    if too_close_to_edge(centre, a, b):
        print(f"Note: the Sun is within {EDGE_MARGIN} px of the frame edge in this video, so its outline is less "
              f"reliable (the ~4 % limitation found in 3c).")

# Initialisation (not timed, as the brief allows): the estimator is set up once from the Sun found above
spin = SpinEstimator(centre, a, b, frame.shape, K)
print(f"Sun centre ({centre[0]:.0f}, {centre[1]:.0f}) px, half-width {a:.0f} px, half-height {b:.0f} px")

# Video recording (camera only), for the offline check later. A background worker writes the frames, so the
# measurement never waits for the file: if the worker falls behind, a frame is left out of the RECORDING only
to_record = queue.Queue(maxsize=60)
record_dropped = 0


def record_worker(path):
    """Write every frame put in the queue to the video file, until it receives None."""

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))
    while True:
        item = to_record.get()
        if item is None:
            break
        writer.write(item)
    writer.release()


recorder = None
if RECORD:
    video_dir = REPO / "data" / "arducam" / "videos" / "live_3e"
    video_dir.mkdir(parents=True, exist_ok=True)
    recorder = threading.Thread(target=record_worker, args=(video_dir / f"live_{stamp}.mp4",))
    recorder.start()

# Running 25 s average of the spin rate, from past readings only
recent = deque()
recent_sum = 0.0

# Main loop: read the newest frame, time-stamp it, process it, print, save
rows = []
skipped = 0             # video test only: frames passed over because the program was too late for them
arrivals = deque(maxlen=31)
start = time.perf_counter()
print(f"Running for {duration / 60:g} min (q in the display window or Ctrl+C stops early). Saving {csv_path.name}")
try:
    while True:

        # Read the next frame (camera: waits for it; video: the frame due now, skipping any we are too late for)
        tic = time.perf_counter()
        if LIVE:
            ok, frame = cap.read()
            if not ok:
                continue
            t = time.perf_counter() - start
        else:
            due = VIDEO_START + (time.perf_counter() - start)
            if video_times[next_index] > due:
                time.sleep(video_times[next_index] - due)
            while next_index + 1 < len(video_times) and video_times[next_index + 1] <= VIDEO_START + (
                    time.perf_counter() - start):
                cap.grab()
                next_index += 1
                skipped += 1
            ok, frame = cap.read()
            if not ok:
                break
            t = video_times[next_index] - VIDEO_START
            next_index += 1
        read_time = time.perf_counter() - tic
        if t >= duration:
            break

        # Hand a clean copy of the frame to the recording worker (takes well under 1 ms; never waits)
        tic = time.perf_counter()
        if recorder is not None:
            try:
                to_record.put_nowait(frame.copy() if SHOW else frame)
            except queue.Full:
                record_dropped += 1
        write_time = time.perf_counter() - tic

        # Frames per second actually reached, over the last 30 frames
        arrivals.append(t)
        fps = (len(arrivals) - 1) / (arrivals[-1] - arrivals[0]) if len(arrivals) > 1 else 0

        # Process the frame (timed): the estimator, then the 25 s average, then the display if on
        tic = time.perf_counter()
        period, n = spin.update(frame, t)
        if period is not None:
            recent.append((t, 2 * np.pi / period))
            recent_sum += 2 * np.pi / period
        while recent and recent[0][0] < t - AVERAGE:
            recent_sum -= recent.popleft()[1]
        average = 2 * np.pi / (recent_sum / len(recent)) if recent else None
        if SHOW:
            cv2.ellipse(frame, (int(centre[0]), int(centre[1])), (int(a), int(b)), 0, 0, 360, (0, 255, 0), 2)
            text = "warming up" if period is None else f"{period:.0f} s per rotation (25 s average {average:.0f} s)"
            cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow("3e live (q = stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        process_time = time.perf_counter() - tic

        # Print the reading for this frame, and keep everything for the CSV
        reading = "warming up" if period is None else f"{period:.0f} s per rotation (25 s average {average:.0f} s)"
        print(f"FPS: {fps:.1f} / Processing time: {process_time:.4f}s / {reading}")
        rows.append([len(rows), t, datetime.now().strftime("%H:%M:%S.%f")[:-3], read_time, process_time, write_time,
                     period, average, n])
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    if recorder is not None:
        to_record.put(None)
        recorder.join()
    cv2.destroyAllWindows()

# Save every frame
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "seconds", "clock", "read_ms", "process_ms", "write_ms", "period_s", "average_25s_s",
                "points"])
    for i, t, clock, r, p, wr, per, avg, n in rows:
        w.writerow([i, f"{t:.3f}", clock, f"{r * 1000:.2f}", f"{p * 1000:.2f}", f"{wr * 1000:.2f}",
                    "" if per is None else f"{per:.2f}", "" if avg is None else f"{avg:.2f}", n])

# Summary: did it keep up, and what did it read?
t = np.array([r[1] for r in rows])
ms = np.array([r[4] for r in rows]) * 1000
gaps = np.diff(t)
periods = np.array([r[6] for r in rows if r[6] is not None])
print(f"\n{len(rows)} frames in {t[-1] - t[0]:.0f} s = {(len(t) - 1) / (t[-1] - t[0]):.1f} frames per second, "
      f"display {'on' if SHOW else 'off'}, video {'recorded' if RECORD else 'not recorded'}")
print(f"processing time: mean {ms.mean():.1f} ms, median {np.median(ms):.1f} ms, 95 % of frames under "
      f"{np.percentile(ms, 95):.1f} ms, slowest {ms.max():.1f} ms; under {LIMIT * 1000:.1f} ms for "
      f"{np.mean(ms < LIMIT * 1000) * 100:.1f} % of frames")
print(f"gaps between frames: median {np.median(gaps) * 1000:.1f} ms, {np.sum(gaps > 1.5 * LIMIT)} gaps longer than "
      f"{1.5 * LIMIT * 1000:.0f} ms (frames the camera or the program skipped)")
if RECORD:
    print(f"frames left out of the recording because the writer was behind: {record_dropped}")
if not LIVE:
    print(f"frames the program skipped because it was too late for them: {skipped} "
          f"(the other gaps are already in the recording)")
if len(periods):
    print(f"rotation period over the run: {2 * np.pi / np.mean(2 * np.pi / periods):.1f} s per rotation")
print("saved", csv_path)
