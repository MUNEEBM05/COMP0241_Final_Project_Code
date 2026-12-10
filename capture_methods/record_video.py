"""Record one Arducam to an MP4 at 1280x800 with a fixed exposure, plus the time of every frame.

Run from the repo root:
    python capture_methods/record_video.py 1            # camera index 1, exposure -11, 25 min (defaults)
    python capture_methods/record_video.py 1 -12        # another exposure
    python capture_methods/record_video.py 1 -11 0.5    # a 30 s test (3rd argument: minutes)

A preview opens: SPACE starts recording, which then stops and saves by itself after the set time.

Saves in data/arducam/videos/Synced_videos/NEW (made if missing):
    video_<date>_<time>.mp4             the video
    video_<date>_<time>_times.csv       frame number, seconds since start, laptop clock (use these for timing and
                                        for syncing two laptops, not the mp4's frame rate, which varies on a webcam)
Press q in the preview window (or Ctrl+C in the terminal) to stop early. The preview shows elapsed and remaining time.
"""
import os
import sys
import time
from datetime import datetime

os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')
import cv2  # noqa: E402

from pathlib import Path  # noqa: E402

index = int(sys.argv[1]) if len(sys.argv) > 1 else 2
exposure = float(sys.argv[2]) if len(sys.argv) > 2 else -11
duration = 60 * float(sys.argv[3]) if len(sys.argv) > 3 else 25 * 60  # seconds; 3rd argument in minutes
W, H = 1280, 800

# Save folder, fixed: <repo>/data/arducam/videos/Synced_videos/NEW (the repo is one level above this file)
REPO = Path(__file__).resolve().parent.parent
out_dir = REPO / 'data' / 'arducam' / 'videos' / 'Synced_videos' / 'NEW'
out_dir.mkdir(parents=True, exist_ok=True)
print(f"Saving to {out_dir}")

cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
for _ in range(10):  # warm up, then set the exposure once the camera streams
    cap.read()
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
ok, frame = cap.read()
if not ok:
    sys.exit(f"Camera {index} gives no images. Check the index (try 0 or 1) and the cable.")
if frame.shape[1] != W or frame.shape[0] != H:
    sys.exit(f"Camera {index} gives {frame.shape[1]}x{frame.shape[0]}, not {W}x{H}. Is it the Arducam?")

# Measure the real frame rate for the mp4 header (the csv keeps the exact times anyway)
t0 = time.perf_counter()
for _ in range(30):
    cap.read()
fps = 30 / (time.perf_counter() - t0)

name = datetime.now().strftime('video_%Y%m%d_%H%M%S')
video_path = out_dir / (name + '.mp4')
times_path = out_dir / (name + '_times.csv')
writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), round(fps, 2), (W, H))
times = open(times_path, 'w')
times.write('frame,seconds,clock\n')
print(f"Camera {index}, {W}x{H}, exposure {exposure}, about {fps:.1f} fps.")
print(f"Aim the camera, then click the preview window and press SPACE to start. It stops by itself after "
      f"{duration / 60:g} min (q stops early).")
while True:  # preview only, nothing saved yet
    ok, frame = cap.read()
    if not ok:
        continue
    small = cv2.resize(frame, (640, 400))
    cv2.putText(small, "READY: SPACE starts recording", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('Recording (q to stop)', small)
    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        break
    if key == ord('q'):
        writer.release()
        times.close()
        cap.release()
        cv2.destroyAllWindows()
        os.remove(video_path)
        os.remove(times_path)
        sys.exit("Quit before recording, nothing saved.")
print(f"Recording to {video_path}, started {datetime.now().strftime('%H:%M:%S')}")

n = 0
start = time.perf_counter()
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame lost, carrying on")
            continue
        t = time.perf_counter() - start
        if t >= duration:
            break
        writer.write(frame)
        times.write(f"{n},{t:.4f},{datetime.now().strftime('%H:%M:%S.%f')[:-3]}\n")
        n += 1
        if n % 5 == 0:  # preview every 5th frame, small, so recording keeps up
            small = cv2.resize(frame, (640, 400))
            left = duration - t
            cv2.putText(small, f"REC {int(t // 60):02d}:{int(t % 60):02d}  left {int(left // 60):02d}:{int(left % 60):02d}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow('Recording (q to stop)', small)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
except KeyboardInterrupt:
    pass
finally:
    t = time.perf_counter() - start
    writer.release()
    times.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {n} frames in {t / 60:.1f} min ({n / max(t, 1e-9):.1f} fps) to {video_path} and {times_path.name}")
