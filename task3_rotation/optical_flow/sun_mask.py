# 3c, step 1: find the Sun once (centre and size), using Sam's Helios mask from Task 1
#
# Run from the repo root to check it on three moments of the synced side video:
#     python task3_rotation/optical_flow/sun_mask.py
# Saves task3_rotation/results/3c/3c_mask_check.png (green outline, red centre)
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO, SYNCED_SIDE_VIDEO

# Sam's segmentation (Helios_Segmentation/seg_helios.py): does not rely on colour, copes with a Sun cut by the frame
sys.path.insert(0, str(REPO / "Helios_Segmentation"))
from seg_helios import method_combined  # noqa: E402


def find_sun(frame):
    """Return the Sun's centre (cx, cy), half-width a, half-height b in pixels, and its mask (0/255)."""

    # Sam's combined method gives a filled mask of the Sun (about 1 s, so it is only used at the start)
    mask = method_combined(frame)

    # Centre = centroid of the mask. Half-width and half-height = half the mask's extent in x and in y
    ys, xs = np.nonzero(mask)
    cx, cy = xs.mean(), ys.mean()
    a, b = (xs.max() - xs.min()) / 2, (ys.max() - ys.min()) / 2

    # Warn if the Sun touches the frame edge (then its size is cut and a or b is too small)
    h, w = mask.shape
    if xs.min() == 0 or ys.min() == 0 or xs.max() == w - 1 or ys.max() == h - 1:
        print("warning: the Sun touches the frame edge, so its size is cut")
    return (cx, cy), a, b, mask


if __name__ == "__main__":

    # Check three moments of the side video: near the start, the middle and near the end
    cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
    panels = []
    for frame_no in (600, 20000, 40000):

        # Find the Sun in this frame and print its centre and size
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        (cx, cy), a, b, mask = find_sun(frame)
        print(f"frame {frame_no}: centre ({cx:.1f}, {cy:.1f}) px, half-width {a:.1f} px, half-height {b:.1f} px")

        # Draw the outline in green and the centre in red, then shrink the picture to a third
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 3)
        cv2.circle(frame, (int(cx), int(cy)), 8, (0, 0, 255), -1)
        cv2.putText(frame, f"frame {frame_no}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
        panels.append(cv2.resize(frame, (640, 400)))
    cap.release()

    # Save the three pictures side by side
    out = REPO / "task3_rotation" / "results" / "3c" / "3c_mask_check.png"
    cv2.imwrite(str(out), np.hstack(panels))
    print("saved", out)