# 3f, step 1: find the Sun in the synced bottom video and check its outline before tracking it
#
# Uses the same find_sun as the side view (Sam's Helios mask, about 1 s, so only once = initialisation).
# Run from the repo root:
#     python task3_rotation/optical_flow/bottom_check_3f.py
# Saves task3_rotation/results/3f/3f_bottom_mask_check.png (green outline, red centre)
import csv
import sys
from bisect import bisect_left
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO, SYNCED_BOTTOM_TIMES, SYNCED_BOTTOM_VIDEO
from sun_mask import find_sun

# Real time of every frame, from the recorder's CSV
with open(SYNCED_BOTTOM_TIMES) as f:
    times = [float(r["seconds"]) for r in csv.DictReader(f)]

# Check three moments: near the start, the middle and near the end of the 25 min
cap = cv2.VideoCapture(str(SYNCED_BOTTOM_VIDEO))
panels = []
for t in (60, 750, 1440):

    # Jump to the first frame at or after t seconds and find the Sun there
    frame_no = bisect_left(times, t)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
    ok, frame = cap.read()
    (cx, cy), a, b, mask = find_sun(frame)

    # Gap between the Sun and the nearest frame edge (live_3e asks for at least 50 px)
    h, w = mask.shape
    gap = min(cx - a, cy - b, w - 1 - (cx + a), h - 1 - (cy + b))
    print(f"{t:5d} s: centre ({cx:.1f}, {cy:.1f}) px, half-width {a:.1f}, half-height {b:.1f}, "
          f"width / height {a / b:.3f}, gap to the edge {gap:.0f} px")

    # Draw the outline in green and the centre in red, then shrink the picture to a third
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(frame, contours, -1, (0, 255, 0), 3)
    cv2.circle(frame, (int(cx), int(cy)), 8, (0, 0, 255), -1)
    cv2.putText(frame, f"{t} s", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    panels.append(cv2.resize(frame, (640, 400)))
cap.release()

# Save the three pictures side by side in a new results/3f folder
out = REPO / "task3_rotation" / "results" / "3f" / "3f_bottom_mask_check.png"
out.parent.mkdir(exist_ok=True)
cv2.imwrite(str(out), np.hstack(panels))
print("saved", out)