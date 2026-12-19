# 3d: one figure and one table of the processing time per frame for every 3d run, against the 33.3 ms limit
#
# Each line shows, for a time on the x-axis, the share of frames that were finished within that time.
# The higher a line is where it crosses the 33.3 ms limit, the more frames beat the frame rate.
#
# Run from the repo root:
#     python task3_rotation/optical_flow/plot_3d.py
# Reads  task3_rotation/results/3d/3d_timing_<label>.csv
# Writes task3_rotation/results/3d/3d_processing_times.png and 3d_summary.csv
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO

# Same look as the report and the 3e figure: Computer Modern sans-serif, 8 pt, at the report's text width
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["cmss10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 8})
TEXT_WIDTH = 6.27   # inches: A4 with the template's 1 inch margins (fullpage), so the figure is used at 100 %

RESULTS = REPO / "task3_rotation" / "results" / "3d"
LIMIT = 1000 / 30   # ms allowed per frame at 30 fps

# The runs to compare: (CSV label, name in the figure, colour). Colour-blind-safe set, all lines solid as in 3e.
# The "after" runs were all made on battery with Best performance in the Anaconda prompt, the same state as the
# 3e live runs, so 3d and 3e compare like for like. The Balanced run shows what the power mode alone costs.
RUNS = [
    ("baseline", "before speed-up (5 min)", "#257de0"),
    ("crop_battery_best", "after speed-up (5 min)", "#f47230"),
    ("show_battery_best", "after, display on (5 min)", "#00b894"),
    ("whole_battery_best", "after, whole video", "#f2a600"),
    ("whole_battery_balanced", "after, whole video, Balanced power mode", "#ee7fac"),
]

# Read each run's processing time per frame, and work out the numbers for the table
table = []
plt.figure(figsize=(TEXT_WIDTH, 3.6))
for label, name, colour in RUNS:
    with open(RESULTS / f"3d_timing_{label}.csv") as f:
        ms = np.sort([float(r["process_ms"]) for r in csv.DictReader(f)])
    under = np.mean(ms < LIMIT) * 100
    table.append([name, len(ms), ms.mean(), np.median(ms), np.percentile(ms, 95), ms.max(), under, int(np.sum(ms >= LIMIT))])

    # Share of frames finished within each time (cumulative), one line per run
    share = np.arange(1, len(ms) + 1) / len(ms) * 100
    plt.plot(ms, share, color=colour, lw=1.2, label=f"{name}: {under:.1f} % in time")

# The limit, the axes and the legend
plt.axvline(LIMIT, color="black", lw=1)
plt.text(LIMIT + 1, 50, "33.3 ms = 1 / 30 fps", color="black", fontsize=7, rotation=90, ha="left", va="center")
plt.xlim(0, 60)
plt.ylim(0, 101)
plt.xlabel("processing time per frame (ms)")
plt.ylabel("frames finished within this time (%)")
plt.title("3d: processing time per frame against the frame rate")
plt.grid(color="0.92")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig(RESULTS / "3d_processing_times.png", dpi=300)

# The same numbers as a table, printed and saved for the report
header = ["run", "frames", "mean (ms)", "median (ms)", "95 % under (ms)", "slowest (ms)", "in time (%)", "late frames"]
with open(RESULTS / "3d_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for row in table:
        w.writerow([row[0], row[1]] + [f"{v:.1f}" for v in row[2:7]] + [row[7]])
print(f"{'run':32s} {'frames':>6s} {'mean':>6s} {'median':>6s} {'95 %':>6s} {'slowest':>8s} {'in time':>8s} {'late':>6s}")
for name, n, mean, median, p95, worst, under, late in table:
    print(f"{name:32s} {n:6d} {mean:6.1f} {median:6.1f} {p95:6.1f} {worst:8.1f} {under:7.1f} % {late:6d}")
print("saved", RESULTS / "3d_processing_times.png", "and", RESULTS / "3d_summary.csv")
