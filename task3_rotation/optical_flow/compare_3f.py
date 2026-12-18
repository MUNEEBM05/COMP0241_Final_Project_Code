# 3f, step 5: the two views compared over the same 25 minutes
#
# No video is read here. The side view's result (3c) and the bottom view's result (3f, step 4) both have the laptop
# clock on every frame, so the two are lined up by that clock and compared at the same moments.
#
# Every comparison uses the angle turned: spin rate x real time between frames, added up. A period over any stretch
# is then  2 pi x (time passed) / (angle turned). Real time matters because the side laptop skipped many frames for
# about 45 s from 11:03:40, and a plain average over frames would count that stretch too little.
#
# Run from the repo root (a few seconds):
#     python task3_rotation/optical_flow/compare_3f.py
# Reads  results/3c/3c_spin_synced_side.csv, results/3f/3f_spin_synced_bottom.csv and the 3b marks
# Writes to task3_rotation/results/3f/:
#     3f_spin_both_views.png      seconds per rotation from both views against clock time, and their difference
#     3f_turns_both_views.csv     each turn by hand and automatically, in both views
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MultipleLocator

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO

# Same look as the other report figures (cmss10, 8 pt, the report's text width)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["cmss10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8})
TEXT_WIDTH = 6.27   # inches: A4 with the template's 1 inch margins (fullpage), so the figure is used at 100 %

RESULTS = REPO / "task3_rotation" / "results"
WINDOW = 25.0       # seconds: length of the moving average, about one swing of the Sun (as in 3c and 3e)
SIDE_BACK = 1.0     # seconds: look-back of the side estimator (rotation_flow.py)
BOTTOM_BACK = 3.0   # seconds: look-back of the bottom estimator (bottom_flow.py)
GAP = 0.2           # seconds: a longer step between two side readings counts as skipped frames (normally 0.035 s)
LOST = 0.1          # a 25 s average is marked unreliable if more than this share of it fell in such gaps
SIDE, BOTTOM = "#257de0", "#f47230"   # colours of the two views


def clock_seconds(text):
    """Clock text 'hh:mm:ss.sss' as seconds since midnight."""
    h, m, s = text.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def clock_text(seconds):
    """Seconds since midnight as 'hh:mm:ss'."""
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}"


def read_view(path, look_back):
    """One view's clock times and the angle turned (radians) up to each of them."""

    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["period_s"]]
    clock = np.array([clock_seconds(r["clock"]) for r in rows])
    spin = 2 * np.pi / np.array([float(r["period_s"]) for r in rows])

    # A reading compares a frame with one look_back earlier, so it describes the moment halfway between them
    clock = clock - look_back / 2

    # Angle turned = spin rate x real time since the frame before, added up
    angle = np.concatenate([[0], np.cumsum(spin[1:] * np.diff(clock))])
    return clock, angle


def average_period(view, start, end):
    """Seconds per rotation between two clock times, from the angle turned between them."""
    clock, angle = view
    return 2 * np.pi * (end - start) / (np.interp(end, clock, angle) - np.interp(start, clock, angle))


def turn_from(view, start):
    """Seconds the view takes to turn 360 degrees from a clock time."""
    clock, angle = view
    return np.interp(np.interp(start, clock, angle) + 2 * np.pi, angle, clock) - start


# Both views, and the stretch of clock time they share
side = read_view(RESULTS / "3c" / "3c_spin_synced_side.csv", SIDE_BACK)
bottom = read_view(RESULTS / "3f" / "3f_spin_synced_bottom.csv", BOTTOM_BACK)
start, end = max(side[0][0], bottom[0][0]), min(side[0][-1], bottom[0][-1])
print(f"shared stretch {clock_text(start)} to {clock_text(end)} ({end - start:.0f} s)")

# 25 s average of each view every 0.1 s: from half a window before each moment to half a window after it
moments = np.arange(start + WINDOW / 2, end - WINDOW / 2, 0.1)
side_avg = average_period(side, moments - WINDOW / 2, moments + WINDOW / 2)
bottom_avg = average_period(bottom, moments - WINDOW / 2, moments + WINDOW / 2)
difference = bottom_avg - side_avg

# Time lost to the side laptop's skipped frames, added up, and the share of each 25 s average that was lost
steps = np.diff(side[0])
lost = np.concatenate([[0], np.cumsum(np.where(steps > GAP, steps, 0))])
share = (np.interp(moments + WINDOW / 2, side[0], lost) - np.interp(moments - WINDOW / 2, side[0], lost)) / WINDOW
clean = share < LOST
print(f"side view: {np.sum(steps > GAP)} gaps over {GAP} s, {lost[-1]:.0f} s in total")

# The marked stretches: where the marking switches on and off
edges = np.flatnonzero(np.diff(np.concatenate([[0], ~clean, [0]])))
for first, last in zip(edges[::2], edges[1::2] - 1):
    print(f"   marked {clock_text(moments[first])} to {clock_text(moments[last])}, "
          f"up to {share[first:last + 1].max() * 100:.0f} % of the average lost")

# How closely the two averages follow each other, with and without the marked moments
for name, use in (("all moments", np.ones(len(moments), bool)), ("without the marked ones", clean)):
    d = difference[use]
    print(f"{name} ({use.mean() * 100:.0f} %): correlation {np.corrcoef(side_avg[use], bottom_avg[use])[0, 1]:.3f}, "
          f"bottom minus side: mean {d.mean():+.1f} s, typical size {np.median(np.abs(d)):.1f} s, "
          f"largest {np.abs(d).max():.1f} s")

# The 3b marks: the bottom feature's clock times and periods, and the three side features' periods
marks = {}
for name in ("bottom_feature1", "side_feature1", "side_feature2", "side_feature3"):
    with open(RESULTS / "3b" / f"3b_marks_synced_{name}.csv") as f:
        marks[name] = list(csv.DictReader(f))

# Each turn: both automatic periods start at the same clock time, the bottom feature's mark
table = []
for k in range(1, len(marks["bottom_feature1"])):
    begin = clock_seconds(marks["bottom_feature1"][k - 1]["clock"])
    by_hand_bottom = float(marks["bottom_feature1"][k]["period_s"])
    by_hand_side = np.mean([float(marks[f"side_feature{n}"][k]["period_s"]) for n in (1, 2, 3)])
    table.append([f"turn {k}", clock_text(begin), by_hand_bottom, turn_from(bottom, begin), by_hand_side,
                  turn_from(side, begin)])

# Last rows: the mean of the turns, and the whole shared stretch (automatic only)
table.append(["mean of turns", ""] + list(np.mean([r[2:] for r in table], axis=0)))
table.append(["whole stretch", clock_text(start), np.nan, average_period(bottom, start, end), np.nan,
              average_period(side, start, end)])

# Save and print the table
header = ["turn", "start (clock)", "bottom by hand (s)", "bottom automatic (s)", "side by hand, mean of 3 (s)",
          "side automatic (s)", "bottom minus side, automatic (s)"]
with open(RESULTS / "3f" / "3f_turns_both_views.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for r in table:
        w.writerow(r[:2] + ["" if np.isnan(v) else f"{v:.2f}" for v in r[2:]] + [f"{r[3] - r[5]:.2f}"])
print("\n                start    bottom hand  bottom auto    side hand    side auto   bottom - side (auto)")
for r in table:
    cells = "".join(f"{'' if np.isnan(v) else f'{v:.1f} s':>13s}" for v in r[2:])
    print(f"{r[0]:14s}{r[1]:>9s}{cells}{r[3] - r[5]:+15.1f} s")

# Figure: both averages on top, their difference underneath, on the same clock axis
fig, (top, low) = plt.subplots(2, 1, figsize=(TEXT_WIDTH, 3.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
top.plot(moments, side_avg, color=SIDE, lw=1, label="side view (6th floor)")
top.plot(moments, bottom_avg, color=BOTTOM, lw=1, label="bottom view (ground floor)")
top.set_ylabel("seconds per rotation")
top.set_title("3f: rotation from the two views at the same time (25 s averages)")
low.plot(moments, difference, color="0.25", lw=0.8)
low.axhline(0, color="black", lw=0.6)
low.set_ylabel("difference (s)")
low.set_xlabel("clock time on 11 Dec (h:min)")

# Grey band: the moments whose 25 s side average lost too many frames
for ax in (top, low):
    ax.fill_between(moments, 0, 1, where=~clean, transform=ax.get_xaxis_transform(), color="0.88", lw=0,
                    label="side view skipped frames" if ax is top else None)
    ax.grid(color="0.92")
top.set_ylim(330, 640)

# Keep the ordinary differences readable: the grey stretch runs off the bottom (its largest value is printed above)
low.set_ylim(-60, 60)
low.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("$-$" if v < 0 else "+" if v > 0 else "") + f"{abs(v):.0f}"))

# Clock labels every 5 minutes
low.xaxis.set_major_locator(MultipleLocator(300))
low.xaxis.set_major_formatter(FuncFormatter(lambda s, _: clock_text(s)[:5]))
low.set_xlim(start, end)

# One legend for both panels, under the figure
low.legend(*top.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, fontsize=7,
           frameon=False)
fig.align_ylabels()
fig.tight_layout()
fig.savefig(RESULTS / "3f" / "3f_spin_both_views.png", dpi=300)
print("\nsaved", RESULTS / "3f" / "3f_spin_both_views.png", "and", RESULTS / "3f" / "3f_turns_both_views.csv")


# The 24 s swing: does it leak into each view's spin?
#
# The Sun also swings on its cable. A true change of spin shows equally in both views, but a swing mistaken for
# spin depends on where the camera stands. So each view's spin is searched for a wobble repeating every 15 to 40 s.
def wobble_size(signal, period):
    """Size of the wave with this period (seconds) in a signal, by least squares on the unmarked moments."""
    phase = 2 * np.pi * moments[clean] / period
    waves = np.column_stack([np.sin(phase), np.cos(phase), np.ones_like(phase)])
    (s, c, _), *_ = np.linalg.lstsq(waves, signal[clean], rcond=None)
    return np.hypot(s, c)


# Spin over 1 s compared with the 25 s average around it, in percent: this leaves only the quick wobble
side_wobble = (side_avg / average_period(side, moments - 0.5, moments + 0.5) - 1) * 100
bottom_wobble = (bottom_avg / average_period(bottom, moments - 0.5, moments + 0.5) - 1) * 100

# The swing itself, seen directly from below: how fast the whole Sun moves up and down the picture (px/s)
with open(RESULTS / "3f" / "3f_spin_synced_bottom.csv") as f:
    swing = np.array([float(r["swing_y_px_s"]) for r in csv.DictReader(f) if r["period_s"]])
swing = np.interp(moments, bottom[0], swing)

# The strongest wobble of each signal, and its period
print("\nstrongest wobble between 15 and 40 s")
trial = np.arange(15, 40, 0.1)
for name, signal, unit in (("swing seen from below", swing, "px/s"),
                           ("spin from the side", side_wobble, "% of the spin"),
                           ("spin from below", bottom_wobble, "% of the spin")):
    sizes = np.array([wobble_size(signal, p) for p in trial])
    print(f"{name:22s} every {trial[sizes.argmax()]:.1f} s, size {sizes.max():.1f} {unit}")
