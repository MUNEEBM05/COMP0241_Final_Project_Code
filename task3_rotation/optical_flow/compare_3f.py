# 3f, step 5: the two views compared over the same 25 minutes
#
# No video is read here. The side view's result (3c) and the bottom view's result (3f, step 4) both have the laptop
# clock on every frame, so the two are lined up by that clock and compared at the same moments.
#
# Every comparison uses the angle turned: spin rate x real time between frames, added up. A period over any stretch
# is then  2 pi x (time passed) / (angle turned). Real time matters because the side laptop skipped many frames for
# about 45 s from 11:03:40, and a plain average over frames would count that stretch too little.
#
# Run from the repo root, after sync_check_3f.py (a few seconds):
#     python task3_rotation/optical_flow/compare_3f.py
# Reads  results/3c/3c_spin_synced_side.csv, results/3f/3f_spin_synced_bottom.csv and the 3b marks
# Writes to task3_rotation/results/3f/:
#     3f_spin_both_views.png      seconds per rotation from both views, their difference in percent, and the swing
#     3f_turns_both_views.csv     each turn by hand and automatically, in both views
#     3f_agreement.csv            how closely the views agree, the skipped frames and the size of the 24 s wobble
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
SIDE, BOTTOM = "#0093AD", "#5E17EB"   # colours of the two views, as in the picture of the 3b marks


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
percent = 100 * (side_avg - bottom_avg) / bottom_avg   # + = the side view reads longer than the bottom view

# Time lost to the side laptop's skipped frames, added up, and the share of each 25 s average that was lost
steps = np.diff(side[0])
lost = np.concatenate([[0], np.cumsum(np.where(steps > GAP, steps, 0))])
share = (np.interp(moments + WINDOW / 2, side[0], lost) - np.interp(moments - WINDOW / 2, side[0], lost)) / WINDOW
clean = share < LOST
print(f"side view: {np.sum(steps > GAP)} gaps over {GAP} s, {lost[-1]:.0f} s in total")

# Numbers for the report, saved at the end
facts = [["side view: gaps over 0.2 s", np.sum(steps > GAP), "gaps"], ["side view: time lost in those gaps", lost[-1], "s"]]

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
    p = percent[use]
    print(f"   side against bottom: mean {p.mean():+.1f} %, typical size {np.median(np.abs(p)):.1f} %, "
          f"largest {np.abs(p).max():.1f} %")
    facts += [[f"{name}: correlation", np.corrcoef(side_avg[use], bottom_avg[use])[0, 1], ""],
              [f"{name}: typical difference", np.median(np.abs(d)), "s"],
              [f"{name}: side against bottom, mean", p.mean(), "%"],
              [f"{name}: side against bottom, typical size", np.median(np.abs(p)), "%"],
              [f"{name}: side against bottom, largest", np.abs(p).max(), "%"]]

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

# Figure: (a) both averages with their difference in percent underneath, (b) the swing seen by both cameras, lined up by
# the laptop clocks only (measured by sync_check_3f.py)
with open(RESULTS / "3f" / "3f_swing_both_views.csv") as f:
    swing_clock, swing_side, swing_bottom = np.array([[float(v) for v in r] for r in list(csv.reader(f))[1:]]).T
fig = plt.figure(figsize=(TEXT_WIDTH, 2.75))
grid = fig.add_gridspec(2, 2, width_ratios=[1.75, 1], height_ratios=[2, 1], left=0.085, right=0.965, top=0.93,
                        bottom=0.235, wspace=0.26, hspace=0.16)
top = fig.add_subplot(grid[0, 0])
low = fig.add_subplot(grid[1, 0], sharex=top)
right = fig.add_subplot(grid[:, 1])

# Grey band: the moments whose 25 s side average lost too many frames
for ax in (top, low):
    band = ax.fill_between(moments, 0, 1, where=~clean, transform=ax.get_xaxis_transform(), color="0.87", lw=0)
side_line, = top.plot(moments, side_avg, color=SIDE, lw=1.1)
bottom_line, = top.plot(moments, bottom_avg, color=BOTTOM, lw=1.1)
top.set_ylim(350, 600)
top.set_ylabel("seconds per rotation")
top.set_title("(a) Rotation, 25 s average", fontsize=8, pad=3)
top.tick_params(labelbottom=False)

# The difference. The first grey stretch runs off the top (its largest value is saved in 3f_agreement.csv)
percent_line, = low.plot(moments, percent, color="0.25", lw=0.9)
low.axhline(0, color="black", lw=0.6)
low.set_ylim(-12, 12)
low.set_ylabel("difference (%)")
low.yaxis.set_major_locator(MultipleLocator(10))
low.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("$-$" if v < 0 else "+" if v > 0 else "") + f"{abs(v):.0f}"))
low.set_xlim(start, end)
low.xaxis.set_major_locator(MultipleLocator(300))

# Three minutes of the swing (about 7 swings)
right.plot(swing_clock, swing_side, color=SIDE, lw=1.1)
right.plot(swing_clock, swing_bottom, color=BOTTOM, lw=1.1)
right.set_xlim(clock_seconds("11:05:00"), clock_seconds("11:08:00"))
right.set_ylim(-0.6, 0.6)
right.set_ylabel("swing speed (px/s)", labelpad=2)
right.set_title("(b) Swing, lined up by clock only", fontsize=8, pad=3)
right.yaxis.set_major_locator(MultipleLocator(0.2))
right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ("$-$" if v < -0.001 else "") + f"{abs(v):.1f}"))
right.xaxis.set_major_locator(MultipleLocator(60))
for ax in (low, right):
    ax.xaxis.set_major_formatter(FuncFormatter(lambda s, _: clock_text(s)[:5]))
    ax.set_xlabel("clock time on 11 Dec (h:min)")
for ax in (top, low, right):
    ax.grid(color="0.92")

# One legend for all panels, under the figure
fig.align_ylabels([top, low])
fig.legend([side_line, bottom_line, percent_line, band],
           ["side view", "bottom view", "difference = (side $-$ bottom) / bottom", "side video skipped frames"],
           loc="lower center", bbox_to_anchor=(0.5, -0.01), ncol=4, fontsize=7.5, columnspacing=1.5, handlelength=1.6,
           frameon=False)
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
    facts += [[f"wobble, {name}: repeats every", trial[sizes.argmax()], "s"], [f"wobble, {name}: size", sizes.max(), unit]]

# Save the numbers the report quotes
with open(RESULTS / "3f" / "3f_agreement.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value", "unit"])
    w.writerows([name, f"{value:.3f}" if "correlation" in name else f"{value:.0f}" if unit == "gaps" else f"{value:.1f}",
                 unit] for name, value, unit in facts)
print("saved", RESULTS / "3f" / "3f_agreement.csv")
