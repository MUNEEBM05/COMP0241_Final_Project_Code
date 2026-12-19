# 3f, step 6: do the two laptop clocks agree? Checked with the Sun's swing, which both cameras see
#
# The two views are lined up by the laptops' clocks. Here the swing is measured in both videos, and the bottom view's
# swing is slid earlier or later until it best matches the side view's. If the clocks agree, the best slide is near 0.
#
# The side camera sees the swing along one direction only (left and right in its picture). The bottom camera sees it
# along two (x and y), and which mix of them matches the side's direction is not known, so it is fitted as well.
# The swing repeats, so a slide of about half a swing (12 s) also fits fairly well: only slides up to 6 s are tried.
#
# Run from the repo root (a few minutes: it goes through the side video once, using every 5th frame):
#     python task3_rotation/optical_flow/sync_check_3f.py
# Writes to task3_rotation/results/3f/:
#     3f_swing_synced_side.csv    the side view's swing speed (delete it to measure again)
#     3f_sync_check.png           the swing seen by both cameras, lined up by the laptop clocks only
#     3f_sync_check.csv           the slide that fits best, over the whole recording and in each third
#     3f_swing_both_views.csv     both swing curves, used by compare_3f.py for the report figure
import csv
import sys
from bisect import bisect_left
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from rotation_flow import LOOK_BACK as SIDE_BACK, SpinEstimator
from bottom_flow import LOOK_BACK as BOTTOM_BACK
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from sun_mask import find_sun

# Same look as the other report figures (cmss10, 8 pt, the report's text width)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["cmss10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8})
TEXT_WIDTH = 6.27   # inches: A4 with the template's 1 inch margins (fullpage), so the figure is used at 100 %

RESULTS = REPO / "task3_rotation" / "results" / "3f"
SIDE_SWING = RESULTS / "3f_swing_synced_side.csv"
EVERY = 5           # use every 5th side frame (about 6 per second, plenty for a 24 s swing)
WINDOW = 25.0       # seconds: slow changes are removed with a moving average of about one swing
SMOOTH = 5.0        # seconds: short average against tracking noise, the same for both views so it adds no slide
SHOWN = ("11:05:00.0", "11:10:00.0")   # clock times drawn in the figure (5 minutes, about 12 swings)
LARGEST = 6.0       # seconds: largest slide tried, a quarter of a swing each way


def clock_seconds(text):
    """Clock text 'hh:mm:ss.sss' as seconds since midnight."""
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def measure_side_swing():
    """Go through the side video with the 3c estimator and save the swing speed it separates from the spin."""

    # Same set-up as 3c: real frame times, camera matrix, and the Sun found once a minute in
    with open(SYNCED_SIDE_TIMES) as f:
        rows = list(csv.DictReader(f))
    times = [float(r["seconds"]) for r in rows]
    K = np.load(REPO / "data" / "stereo" / "long_stereo" / "calibration" / "stereo_calibration.npz")["K1"]
    cap = cv2.VideoCapture(str(SYNCED_SIDE_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, bisect_left(times, 60))
    ok, frame = cap.read()
    centre, a, b, _ = find_sun(frame)
    spin = SpinEstimator(centre, a, b, frame.shape, K)

    # Every 5th frame from the start; the others are skipped without decoding them fully
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = []
    for i in range(len(times)):
        if not cap.grab():
            break
        if i % 6000 == 0:
            print(f"frame {i} of {len(times)}")
        if i % EVERY:
            continue
        ok, frame = cap.retrieve()
        period, _ = spin.update(frame, times[i])
        if period is not None:
            out.append([i, rows[i]["clock"], f"{spin.swing:.3f}"])
    cap.release()

    with open(SIDE_SWING, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "clock", "swing_px_s"])
        w.writerows(out)


def read_columns(path, columns, look_back):
    """Clock times (moved to the middle of each reading, as in compare_3f.py) and the chosen columns."""
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r[columns[0]]]
    clock = np.array([clock_seconds(r["clock"]) for r in rows]) - look_back / 2
    return clock, [np.array([float(r[c]) for r in rows]) for c in columns]


def swing_only(signal):
    """A signal (10 values per second) without its tracking noise (5 s average) and slow changes (25 s average)."""
    short, long = int(SMOOTH * 10), int(WINDOW * 10)
    return np.convolve(signal, np.ones(short) / short, "same") - np.convolve(signal, np.ones(long) / long, "same")


# The swing in both views, 10 values per second on the same clock
if not SIDE_SWING.exists():
    measure_side_swing()
side_clock, (side,) = read_columns(SIDE_SWING, ["swing_px_s"], SIDE_BACK)
bottom_clock, bottom = read_columns(RESULTS / "3f_spin_synced_bottom.csv", ["swing_x_px_s", "swing_y_px_s"],
                                    BOTTOM_BACK)
moments = np.arange(max(side_clock[0], bottom_clock[0]), min(side_clock[-1], bottom_clock[-1]), 0.1)
side = swing_only(np.interp(moments, side_clock, side))
x, y = [swing_only(np.interp(moments, bottom_clock, v)) for v in bottom]


def best_slide(first, last):
    """Slide (s) at which the bottom swing best matches the side swing between two positions, and how well it does."""
    results = []
    for slide in range(-int(LARGEST * 10), int(LARGEST * 10) + 1):

        # Mix of the bottom's x and y that comes closest to the side swing, by least squares
        both = np.column_stack([x[first + slide:last + slide], y[first + slide:last + slide]])
        target = side[first:last]
        mix, *_ = np.linalg.lstsq(both, target, rcond=None)
        results.append((np.corrcoef(both @ mix, target)[0, 1], slide / 10))
    match, slide = max(results)
    return slide, match


# The whole recording, then each third on its own: a real clock offset should come out the same every time.
# One window is left out at each end, where the moving average is incomplete
first, last = int(WINDOW * 10), len(moments) - int(WINDOW * 10)
cuts = np.linspace(first, last, 4).astype(int)
print("\nslide that best matches the two swings (+ = the bottom clock is ahead of the side clock)")
slides = []
for name, i, j in [("whole recording", first, last)] + [(f"third {k + 1}", cuts[k], cuts[k + 1]) for k in range(3)]:
    slide, match = best_slide(i, j)
    slides.append([name, f"{slide:.1f}", f"{match:.2f}"])
    print(f"{name:16s} {slide:+.1f} s   (match {match:.2f}, 1 = perfect)")
with open(RESULTS / "3f_sync_check.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stretch", "best slide (s)", "match (1 = perfect)"])
    w.writerows(slides)

# Figure: both swings against clock time with no slide, so any clock offset would show as one line trailing the other.
# The bottom's x and y are mixed as fitted above, which also brings them to the side view's scale
both = np.column_stack([x, y])
mix, *_ = np.linalg.lstsq(both[first:last], side[first:last], rcond=None)
with open(RESULTS / "3f_swing_both_views.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["clock (s since midnight)", "side swing (px/s)", "bottom swing, scaled to the side (px/s)"])
    w.writerows([f"{t:.1f}", f"{one:.4f}", f"{two:.4f}"] for t, one, two in zip(moments, side, both @ mix))
fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.2))
ax.plot(moments, side, color="#257de0", lw=1.2, label="side view (6th floor)")
ax.plot(moments, both @ mix, color="#f47230", lw=1.2, label="bottom view (ground floor), scaled to the side view")
ax.set_xlim(clock_seconds(SHOWN[0]), clock_seconds(SHOWN[1]))
ax.xaxis.set_major_locator(MultipleLocator(60))
ax.xaxis.set_major_formatter(FuncFormatter(lambda s, _: f"{int(s) // 3600}:{int(s) // 60 % 60:02d}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("$-$" if v < -0.001 else "") + f"{abs(v):.1f}"))
ax.set_xlabel("clock time on 11 Dec (h:min)")
ax.set_ylabel("swing speed (px/s)")
ax.set_title("3f: the same swing seen by both cameras, lined up by the laptop clocks")
ax.grid(color="0.92")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(RESULTS / "3f_sync_check.png", dpi=300)
print("saved", RESULTS / "3f_sync_check.png")
