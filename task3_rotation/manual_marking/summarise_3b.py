# 3b: put every manually measured period into ONE table, with the averages, for the report
#
# Run from the repo root:
#     python task3_rotation/manual_marking/summarise_3b.py
# Reads  task3_rotation/results/3b/3b_marks_*.csv   (written by manual_period.py)
# Writes task3_rotation/results/3b/3b_summary.csv   (open it in Excel, or copy it into the Overleaf table)
import csv
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO

RESULTS = REPO / "task3_rotation" / "results" / "3b"

# Which marks file is which column, with a plain name for the report
COLUMNS = [
    ("3b_marks_synced_side_feature1.csv", "Side, feature 1: middle crack (s)"),
    ("3b_marks_synced_side_feature2.csv", "Side, feature 2: top crack (s)"),
    ("3b_marks_synced_side_feature3.csv", "Side, feature 3: bottom crack (s)"),
    ("3b_marks_synced_bottom_feature1.csv", "Bottom, rim streak (s)"),
]


# The periods in one marks file, in turn order (the first mark has no period)
def periods(name):
    with open(RESULTS / name) as f:
        return [float(r["period_s"]) for r in csv.DictReader(f) if r["period_s"]]


data = {title: periods(name) for name, title in COLUMNS}
side = [data[title] for _, title in COLUMNS[:3]]
bottom = data[COLUMNS[3][1]]
turns = len(bottom)

# One row per turn: the three side features, their mean and spread, the bottom view, and side minus bottom
header = ["Turn"] + [title for _, title in COLUMNS[:3]] + ["Side mean (s)", "Spread between side features (s)",
                                                           COLUMNS[3][1], "Side mean minus bottom (s)"]
rows = []
for t in range(turns):
    feats = [f[t] for f in side]
    side_mean = statistics.mean(feats)
    rows.append([f"Turn {t + 1}"] + feats + [side_mean, max(feats) - min(feats), bottom[t], side_mean - bottom[t]])

# Mean and standard deviation of every column over the turns (how much the period changes from turn to turn)
for label, func in (("Mean over turns", statistics.mean), ("Standard deviation over turns", statistics.stdev)):
    rows.append([label] + [func([r[c] for r in rows[:turns]]) for c in range(1, len(header))])

# Save with 2 decimals
with open(RESULTS / "3b_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(header)
    for r in rows:
        w.writerow([r[0]] + [f"{v:.2f}" for v in r[1:]])

# Print the table, plus the numbers that use all 9 side periods together
for r in [header] + rows:
    print(" | ".join(r[:1] + [v if isinstance(v, str) else f"{v:.2f}" for v in r[1:]]))
all_side = [p for f in side for p in f]
print(f"\nAll {len(all_side)} side periods: mean {statistics.mean(all_side):.2f} s, "
      f"standard deviation {statistics.stdev(all_side):.2f} s")
print("saved", RESULTS / "3b_summary.csv")
