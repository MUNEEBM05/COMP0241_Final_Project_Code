# 3f, step 3: report figure of the two views at the same moment, with the surface movement drawn as arrows
#
# For one clock time, takes the frame from each synced video whose CSV clock is nearest to it, and the frame about
# 3 s earlier (as in the bottom estimator; the side one uses 1 s), so the arrows stand out from the tracking noise.
# Corner points on the Sun are followed from the earlier frame to the later one, with the same steps and
# settings as the two spin estimators (blur, Shi-Tomasi corners inside 80 % of the Sun, Lucas-Kanade forward and
# back). The arrows show why the two views need different models: from below the points turn around the centre like
# a wheel, from the side they slide sideways. In the bottom view the swing shift (fitted as in bottom_flow.py) is taken
# out, because at some moments it is as large as the turn and hides the wheel pattern.
#
# Run from the repo root:
#     python task3_rotation/optical_flow/figure_views_3f.py
# Writes task3_rotation/results/3f/3f_two_views.png
import csv
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO, SYNCED_BOTTOM_TIMES, SYNCED_BOTTOM_VIDEO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from rotation_flow import FB_LIMIT, INNER, MAX_POINTS
from sun_mask import find_sun

# Same look as the other report figures (cmss10, 8 pt, the report's text width)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["cmss10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8})
TEXT_WIDTH = 6.27   # inches: A4 with the template's 1 inch margins (fullpage), so the figure is used at 100 %

WHEN = "11:10:00"   # clock time shown (middle of the recording, during turn 2)
GAP = 3.0           # seconds between the two frames of each view
SCALE = 20          # arrows are drawn this many times longer than the movement in 1 s
EVERY = 2           # draw every 2nd point, so the arrows do not cover each other
MARGIN = 60         # px of background kept around the Sun in each picture


def clock_seconds(text):
    """Clock text 'hh:mm:ss.sss' as seconds since midnight."""
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def track_view(video, times_csv, when):
    """Frame nearest to the clock time, its clock text, the Sun's outline, and points tracked over the last ~3 s."""

    # Frame whose CSV clock is nearest to the chosen time, and the frame about GAP seconds before it
    with open(times_csv) as f:
        texts = [r["clock"] for r in csv.DictReader(f)]
    clocks = np.array([clock_seconds(c) for c in texts])
    new = int(np.argmin(np.abs(clocks - clock_seconds(when))))
    old = int(np.argmin(np.abs(clocks - (clocks[new] - GAP))))

    # Read both frames and find the Sun in the earlier one (as the estimators do at the start)
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, old)
    ok, frame_old = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, new)
    ok, frame_new = cap.read()
    cap.release()
    (cx, cy), a, b, _ = find_sun(frame_old)

    # Grey and lightly blurred, as in the estimators
    grey_old = cv2.GaussianBlur(cv2.cvtColor(frame_old, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    grey_new = cv2.GaussianBlur(cv2.cvtColor(frame_new, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    # Corner points inside 80 % of the Sun in the earlier frame
    inner = np.zeros(grey_old.shape, np.uint8)
    cv2.ellipse(inner, (int(cx), int(cy)), (int(INNER * a), int(INNER * b)), 0, 0, 360, 255, -1)
    p0 = cv2.goodFeaturesToTrack(grey_old, MAX_POINTS, 0.01, 7, mask=inner)

    # Follow them forward and back, and keep the points that return to where they started
    p1, ok1, _ = cv2.calcOpticalFlowPyrLK(grey_old, grey_new, p0, None, winSize=(21, 21), maxLevel=2)
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(grey_new, grey_old, p1, None, winSize=(21, 21), maxLevel=2)
    good = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.linalg.norm(back - p0, axis=2).ravel() < FB_LIMIT)
    p0, p1 = p0[good].reshape(-1, 2), p1[good].reshape(-1, 2)

    # Bottom view only: fit a turn plus a shift to the movements (the model of bottom_flow.py) and take the shift out
    if video == SYNCED_BOTTOM_VIDEO:
        x, y = ((p0 + p1) / 2 - [cx, cy]).T
        n = len(x)
        design = np.zeros((2 * n, 3))
        design[:n, 0], design[n:, 0] = -y, x
        design[:n, 1], design[n:, 2] = 1, 1
        (angle, sx, sy), *_ = np.linalg.lstsq(design, np.concatenate([p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]]),
                                             rcond=None)
        p1 = p1 - [sx, sy]

    # Movement per second (the two frames are not exactly GAP seconds apart)
    dt = clocks[new] - clocks[old]
    print(f"{video.stem}: frame {new}, clock {texts[new]}, {len(p0)} points, "
          f"median movement {np.median(np.linalg.norm(p1 - p0, axis=1)) / dt:.2f} px/s")
    return cv2.cvtColor(frame_new, cv2.COLOR_BGR2RGB), texts[new], (cx, cy, a, b), p0, (p1 - p0) / dt


# Track both views at the same clock time
views = [("(a) Bottom view, ground floor, looking up", SYNCED_BOTTOM_VIDEO, SYNCED_BOTTOM_TIMES),
         ("(b) Side view, 6th floor", SYNCED_SIDE_VIDEO, SYNCED_SIDE_TIMES)]
panels = []
for title, video, times_csv in views:

    # Cut each picture down to the Sun plus a margin, and move the points into the cut-out
    image, clock, (cx, cy, a, b), p0, speed = track_view(video, times_csv, WHEN)
    H, W = image.shape[:2]
    x0, y0 = max(0, int(cx - a) - MARGIN), max(0, int(cy - b) - MARGIN)
    x1, y1 = min(W, int(cx + a) + MARGIN), min(H, int(cy + b) + MARGIN)
    panels.append((title, clock, image[y0:y1, x0:x1], p0 - [x0, y0], speed, (cx - x0, cy - y0)))

# Two pictures side by side at the same height (widths follow each cut-out's shape)
ratios = [p[2].shape[1] / p[2].shape[0] for p in panels]
fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.0), gridspec_kw={"width_ratios": ratios})
for ax, (title, clock, image, p0, speed, centre) in zip(axes, panels):

    # The picture, the arrows (every 2nd point, drawn SCALE times longer; the picture's y axis already points down,
    # like the image's) and the Sun's centre
    ax.imshow(image)
    ax.quiver(p0[::EVERY, 0], p0[::EVERY, 1], speed[::EVERY, 0], speed[::EVERY, 1], color="#00e5ff",
              angles="xy", scale_units="xy", scale=1 / SCALE, width=0.004, headwidth=4, headlength=4)
    ax.plot(*centre, "+", color="white", markersize=8, markeredgewidth=1.2)
    ax.set_title(f"{title}\nclock {clock}", fontsize=8)
    ax.axis("off")

# Note on the arrow length under the pictures, then save
fig.text(0.5, 0.02, f"Arrows: speed of tracked surface points (measured over {GAP:.0f} s), drawn as {SCALE} s of "
                    "movement.\nBottom view: swing shift removed. + = the Sun's centre.", ha="center")
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = REPO / "task3_rotation" / "results" / "3f" / "3f_two_views.png"
fig.savefig(out, dpi=300)
print("saved", out)