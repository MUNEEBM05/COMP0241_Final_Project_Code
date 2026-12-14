"""Take single photos with one Arducam at 1280x800.

Run from the repo root:
    python capture_methods/take_photo.py 2              # camera index 2, automatic exposure
    python capture_methods/take_photo.py 2 -11          # fixed exposure (as for the Sun recordings)

1. A folder window opens first (starts in data/arducam/photos): pick or make the folder to save in.
2. The live preview opens: SPACE saves a photo (photo_<date>_<time>_<ms>.jpg), as many as you like, q quits.
"""
import os
import sys
from datetime import datetime

os.environ.setdefault('OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS', '0')
import cv2  # noqa: E402

from choose_folder import REPO, choose_folder  # noqa: E402

index = int(sys.argv[1]) if len(sys.argv) > 1 else 2
exposure = float(sys.argv[2]) if len(sys.argv) > 2 else None
W, H = 1280, 800

# Pick the save folder before the camera opens
out_dir = choose_folder("Where should the photos be saved?", REPO / 'data' / 'arducam' / 'photos')

cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
for _ in range(10):
    cap.read()
if exposure is not None:
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
ok, frame = cap.read()
if not ok:
    sys.exit(f"Camera {index} gives no images. Check the index (try 0 or 1) and the cable.")
if frame.shape[1] != W or frame.shape[0] != H:
    sys.exit(f"Camera {index} gives {frame.shape[1]}x{frame.shape[0]}, not {W}x{H}. Is it the Arducam?")

print(f"Camera {index}, {W}x{H}, exposure {'auto' if exposure is None else exposure}. SPACE saves a photo, q quits.")
saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        continue
    cv2.imshow('Photo (SPACE save, q quit)', cv2.resize(frame, (960, 600)))
    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        # Milliseconds in the name, so two quick presses never overwrite each other
        path = out_dir / (datetime.now().strftime('photo_%Y%m%d_%H%M%S_%f')[:-3] + '.jpg')
        cv2.imwrite(str(path), frame)
        saved += 1
        print(f"Saved {path.name} ({saved} so far)")
    elif key == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
print(f"{saved} photos in {out_dir}")
