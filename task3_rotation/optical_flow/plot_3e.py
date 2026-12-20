# 3e: one figure and one table for the three live runs at Marshgate (15 Dec, 6th floor, laptop on battery)
#
# Left: the seconds per rotation the program printed live (25 s average), against the clock time, for all three
# runs, with the 3b and 3c results as reference lines. Each run's period over the whole run is in the legend.
# Right: the share of frames processed within each time, against the 33.3 ms limit (same style as 3d).
#
# Run from the repo root:
#     python task3_rotation/optical_flow/plot_3e.py
# Reads  task3_rotation/results/3e/3e_live_run*.csv
# Writes task3_rotation/results/3e/3e_live_runs.png and 3e_summary.csv
import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO

# Same look as the report: its template uses Computer Modern sans-serif (cmbright), at the report's text width
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["cmss10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8})
TEXT_WIDTH = 6.27   # inches: A4 with the template's 1 inch margins (fullpage), so the figure is used at 100 %

RESULTS = REPO / "task3_rotation" / "results" / "3e"
LIMIT = 1000 / 30   # ms allowed per frame at 30 fps
DAY = "2026-12-15"  # day of the live runs

# Reference results: (value in s, label, colour, line style)
MANUAL_3B = (447.7, "3b by hand", "#7b2cbf", "-")       # purple
VIDEO_3C = (451.7, "3c video", "#d62728", "-")       # red: every second counts equally (3f_turns_both_views.csv)

# The runs: (file, name in the figure, display on or off, colour). Colour-blind-safe set as in 3d
RUNS = [
    ("3e_live_run1_display_off_15min_20261215_115124.csv", "run 1: display off", "off", "#257de0"),
    ("3e_live_run2_display_on_2min_filmed_20261215_121332.csv", "run 2: display on", "on", "#f47230"),
    ("3e_live_run3_display_on_8min_20261215_122249.csv", "run 3: display on", "on", "#00b894"),
]


def read_run(path):
    # One run's CSV as arrays: clock time (datetime), seconds, processing time, live period and live 25 s average
    with open(path) as f:
        rows = list(csv.DictReader(f))
    clock = np.array([datetime.strptime(f"{DAY} {r['clock']}", "%Y-%m-%d %H:%M:%S.%f") for r in rows])
    seconds = np.array([float(r["seconds"]) for r in rows])
    ms = np.array([float(r["process_ms"]) for r in rows])
    period = np.array([float(r["period_s"]) if r["period_s"] else np.nan for r in rows])
    average = np.array([float(r["average_25s_s"]) if r["average_25s_s"] else np.nan for r in rows])
    return clock, seconds, ms, period, average


fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.85), gridspec_kw={"width_ratios": [1.5, 1]})
table = []
for file, name, display, colour in RUNS:
    clock, seconds, ms, period, average = read_run(RESULTS / file)

    # Period over the whole run = from the average spin rate (2 pi / period), like the live summary
    whole = 2 * np.pi / np.nanmean(2 * np.pi / period)
    length = seconds[-1] - seconds[0]
    fps = (len(seconds) - 1) / length
    under = np.mean(ms < LIMIT) * 100
    gaps = np.sum(np.diff(seconds) > 1.5 * LIMIT / 1000)
    start, end = clock[0].strftime("%H:%M:%S"), clock[-1].strftime("%H:%M:%S")
    table.append([name, display, start, end, len(ms), length, fps, ms.mean(), np.median(ms),
                  np.percentile(ms, 95), ms.max(), under, gaps, whole])

    # Left: the live 25 s average as printed; the legend gives the run's times, length and whole-run period
    times = f"{clock[0]:%H:%M}-{clock[-1]:%H:%M} ({length / 60:.0f} min)"
    left.plot(clock, average, color=colour, lw=1, label=f"{name}, {times}: {whole:.1f} s")

    # Right: share of frames finished within each time (cumulative)
    sorted_ms = np.sort(ms)
    share = np.arange(1, len(ms) + 1) / len(ms) * 100
    right.plot(sorted_ms, share, color=colour, lw=1.2, label=f"{name}: {under:.1f} % in time")

# Left panel: the 3b and 3c reference lines, labelled in their own colour in the gap between run 2 and run 3
gap = datetime.strptime(f"{DAY} 12:17:00", "%Y-%m-%d %H:%M:%S")
for (value, label, colour, style), above in [(MANUAL_3B, False), (VIDEO_3C, True)]:
    left.axhline(value, color=colour, lw=1, ls=style)
    left.text(gap, value + 6 if above else value - 6, f"{label} {value} s", color=colour, fontsize=7,
              ha="center", va="bottom" if above else "top")
left.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
left.set_ylim(250, 800)
left.set_xlabel("clock time on 15 Dec (h:min)")
left.set_ylabel("seconds per rotation")
left.set_title("(a) Live 25 s average, with the period of each run", fontsize=8, pad=3)
left.grid(color="0.92")
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7, frameon=False)

# Right panel: the 33.3 ms limit, axes, legend
right.axvline(LIMIT, color="black", lw=1)
right.text(LIMIT + 1, 50, "33.3 ms = 1 / 30 fps", color="black", fontsize=7, rotation=90, ha="left", va="center")
right.set_xlim(0, 60)
right.set_ylim(0, 101)
right.set_xlabel("processing time per frame (ms)")
right.set_ylabel("frames finished within this time (%)")
right.set_title("(b) Processing time per frame, live", fontsize=8, pad=3)
right.grid(color="0.92")
right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7, frameon=False)
fig.tight_layout(pad=0.3, w_pad=1.2)

# The empty strip under the legends (0.2 inches) is left out of the saved picture
fig.savefig(RESULTS / "3e_live_runs.png", dpi=300, bbox_inches=Bbox([[0, 0.2], [TEXT_WIDTH, 2.85]]))

# The same numbers as a table, printed and saved for the report
header = ["run", "display", "start", "end", "frames", "length (s)", "frames per second", "mean (ms)",
          "median (ms)", "95 % under (ms)", "slowest (ms)", "in time (%)", "gaps over 50 ms", "period (s)"]
with open(RESULTS / "3e_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for row in table:
        w.writerow(row[:5] + [f"{v:.1f}" for v in row[5:12]] + [row[12], f"{row[13]:.1f}"])
print(f"{'run':20s} {'start':>8s} {'end':>8s} {'frames':>6s} {'fps':>5s} {'mean':>5s} {'95 %':>5s} "
      f"{'slowest':>8s} {'in time':>8s} {'period':>7s}")
for name, display, start, end, n, length, fps, mean, median, p95, worst, under, gaps, whole in table:
    print(f"{name:20s} {start:>8s} {end:>8s} {n:6d} {fps:5.1f} {mean:5.1f} {p95:5.1f} {worst:8.1f} "
          f"{under:7.1f} % {whole:7.1f}")
print("saved", RESULTS / "3e_live_runs.png", "and", RESULTS / "3e_summary.csv")