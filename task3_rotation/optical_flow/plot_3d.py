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

RESULTS = REPO / "task3_rotation" / "results" / "3d"
LIMIT = 1000 / 30   # ms allowed per frame at 30 fps

# The runs to compare: (CSV label, name in the figure, colour, line style). The colours are a colour-blind-safe set
RUNS = [
    ("baseline", "before speed-up (5 min)", "#257de0", "-"),
    ("crop_ext", "after speed-up (5 min)", "#f47230", "-"),
    ("show", "after, display on (5 min)", "#00b894", "--"),
    ("whole_plugged", "after, whole video", "#f2a600", "-"),
    ("whole_battery_balanced", "after, whole video, on battery", "#ee7fac", ":"),
]

# Read each run's processing time per frame, and work out the numbers for the table
table = []
plt.figure(figsize=(8, 5.2))
for label, name, colour, style in RUNS:
    with open(RESULTS / f"3d_timing_{label}.csv") as f:
        ms = np.sort([float(r["process_ms"]) for r in csv.DictReader(f)])
    under = np.mean(ms < LIMIT) * 100
    table.append([name, len(ms), ms.mean(), np.median(ms), np.percentile(ms, 95), ms.max(), under])

    # Share of frames finished within each time (cumulative), one line per run
    share = np.arange(1, len(ms) + 1) / len(ms) * 100
    plt.plot(ms, share, style, color=colour, lw=2, label=f"{name}: {under:.1f} % in time")

# The limit, the axes and the legend
plt.axvline(LIMIT, color="0.3", lw=1)
plt.text(LIMIT, 102, "33.3 ms = 1 / 30 fps", color="0.3", ha="center", va="bottom")
plt.xlim(0, 60)
plt.ylim(0, 101)
plt.xlabel("processing time per frame (ms)")
plt.ylabel("frames finished within this time (%)")
plt.title("3d: processing time per frame against the frame rate", pad=22)
plt.grid(color="0.92")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9, frameon=False)
plt.tight_layout()
plt.savefig(RESULTS / "3d_processing_times.png", dpi=200)

# The same numbers as a table, printed and saved for the report
header = ["run", "frames", "mean (ms)", "median (ms)", "95 % under (ms)", "slowest (ms)", "in time (%)"]
with open(RESULTS / "3d_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for row in table:
        w.writerow([row[0], row[1]] + [f"{v:.1f}" for v in row[2:]])
print(f"{'run':32s} {'frames':>6s} {'mean':>6s} {'median':>6s} {'95 %':>6s} {'slowest':>8s} {'in time':>8s}")
for name, n, mean, median, p95, worst, under in table:
    print(f"{name:32s} {n:6d} {mean:6.1f} {median:6.1f} {p95:6.1f} {worst:8.1f} {under:7.1f} %")
print("saved", RESULTS / "3d_processing_times.png", "and", RESULTS / "3d_summary.csv")
