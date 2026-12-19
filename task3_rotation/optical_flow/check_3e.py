# 3e, check: were the live readings right? Tested on the saved videos of the live runs, without the spin model
#
# After one full turn the Sun looks the same again. So for a picture at one moment, the script finds the later picture
# that looks most like it. The time between the two is a rotation period that uses no sphere, no outline fit and no
# optical flow, only the surface pattern. The angle the live program added up over the same time should be 360 degrees.
#
# 1. The matching itself is tested on the 11 Dec side video, where the turns were also timed by hand (3b).
# 2. Every live run long enough for a full turn is checked against itself.
# 3. Runs 2 and 3 are matched to run 1, to see if they really passed the same piece of surface faster or slower.
#
# Run from the repo root (several minutes: it reads the four videos once):
#     python task3_rotation/optical_flow/check_3e.py
# Reads  the live videos, results/3e/3e_live_run*.csv, results/3b/3b_marks_synced_side_feature1.csv
# Writes results/3e/3e_check_turns.csv, 3e_check_against_run1.csv and 3e_check_summary.csv
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import REPO, SYNCED_SIDE_TIMES, SYNCED_SIDE_VIDEO
from sun_mask import find_sun

RESULTS = REPO / "task3_rotation" / "results"
LIVE_VIDEOS = REPO / "data" / "arducam" / "videos" / "live_3e"
RUNS = {1: "run1_display_off_15min_20261215_115124", 2: "run2_display_on_2min_filmed_20261215_121332",
        3: "run3_display_on_8min_20261215_122249"}

STEP = 1.0                # seconds between the pictures that are compared
EVERY = 20                # seconds between the start moments that are checked
SHORTEST, LONGEST = 330, 560   # seconds: a full turn is looked for in this range
INSIDE = 0.8              # part of the Sun's radius that is compared (the edge is squashed and dark)
SHIFTS = (-4, -2, 0, 2, 4)     # pixels up and down, so the swing does not spoil the match
LOWEST_MATCH = 0.5        # 1 = same picture. Below this there is no real match


def read_pictures(video, times, box=None):
    """One picture per STEP seconds, cut to the Sun, small, with the slow light changes taken out. Also the cut-out."""

    cap = cv2.VideoCapture(str(video))
    pictures, moments, due = [], [], times[0]
    for t in times:
        if not cap.grab():
            break
        if t < due:
            continue
        ok, frame = cap.retrieve()

        # The Sun is found once, in the first picture, unless the cut-out is given
        if box is None:
            (cx, cy), a, b, _ = find_sun(frame)
            size = int(min(a, b, cx, cy, frame.shape[1] - cx, frame.shape[0] - cy))
            box = (int(cy) - size, int(cy) + size, int(cx) - size, int(cx) + size)
        grey = cv2.cvtColor(frame[box[0]:box[1], box[2]:box[3]], cv2.COLOR_BGR2GRAY)
        grey = cv2.resize(grey, (250, 250), interpolation=cv2.INTER_AREA).astype(np.float32)
        pictures.append(grey - cv2.GaussianBlur(grey, (0, 0), 10))
        moments.append(t)
        due += STEP
    cap.release()
    return np.array(moments), np.array(pictures), box


def compare_pictures(one, many):
    """How alike one picture is to each of many (correlation inside the disc), at its best up or down shift."""

    y, x = np.mgrid[:250, :250] - 124.5
    disc = x ** 2 + y ** 2 < (INSIDE * 125) ** 2

    def as_row(picture):
        values = picture[disc] - picture[disc].mean()
        return values / np.linalg.norm(values)

    shifted = np.array([as_row(np.roll(one, s // 2, axis=0)) for s in SHIFTS])
    return (shifted @ np.array([as_row(p) for p in many]).T).max(axis=0)


def best_moment(one, moments, pictures):
    """The moment whose picture looks most like this one (between two pictures if needed), and how alike they are."""

    alike = compare_pictures(one, pictures)
    i = int(alike.argmax())

    # No peak at the end of the range: the true match may lie outside it
    if i in (0, len(alike) - 1) or alike[i] < LOWEST_MATCH:
        return None, alike[i]

    # A parabola through the best three pictures gives the moment to a fraction of a second
    before, peak, after = alike[i - 1:i + 2]
    part = 0.5 * (before - after) / (before - 2 * peak + after)
    return moments[i] + part * (moments[i + 1] - moments[i]), peak


def added_angle(times, periods):
    """The angle in degrees the program had added up at each frame. Frames without a reading take the mean speed."""

    speed = np.array([360 / float(p) if p else np.nan for p in periods])
    speed[np.isnan(speed)] = np.nanmean(speed)
    return np.concatenate([[0], np.cumsum(speed[1:] * np.diff(times))])


# The main results, saved at the end for the report
summary = []

# 1. Test the matching itself where the answer is known: the middle crack's hand marks of 3b
print("Matching against hand timing (11 Dec side video, middle crack)")
with open(SYNCED_SIDE_TIMES) as f:
    side_times = np.array([float(r["seconds"]) for r in csv.DictReader(f)])
with open(RESULTS / "3b" / "3b_marks_synced_side_feature1.csv") as f:
    marks = [float(r["seconds"]) for r in csv.DictReader(f)]
moments, pictures, _ = read_pictures(SYNCED_SIDE_VIDEO, side_times)
errors = []
for start, end in zip(marks[:-1], marks[1:]):
    inside = (moments > start + SHORTEST) & (moments < start + LONGEST)
    found, alike = best_moment(pictures[np.argmin(abs(moments - start))], moments[inside], pictures[inside])

    # The picture nearest the mark can be up to half a step away from it, so count from that picture
    first = moments[np.argmin(abs(moments - start))]
    if found is None:
        print(f"  from {start:7.1f} s: no match")
        continue
    errors.append(found - first - (end - start))
    print(f"  from {start:7.1f} s: by matching {found - first:6.1f} s, by hand {end - start:6.1f} s, "
          f"difference {errors[-1]:+.1f} s, alike {alike:.2f}")

summary.append(["matching against hand timing, largest error (s)", f"{np.abs(errors).max():.1f}"])

# 2. Each live run against itself, one turn later. The camera did not move between the runs, so all three use the
# cut-out of run 1, and their pictures can also be compared with each other in step 3
cut_out = None
live = {}
turns = []
print("\nLive runs against themselves, one turn later")
for run, name in RUNS.items():
    with open(RESULTS / "3e" / f"3e_live_{name}.csv") as f:
        rows = list(csv.DictReader(f))
    times = np.array([float(r["seconds"]) for r in rows])
    angle = added_angle(times, [r["period_s"] for r in rows])
    moments, pictures, cut_out = read_pictures(LIVE_VIDEOS / f"live_{name}.mp4", times, cut_out)
    live[run] = (times, angle, moments, pictures)

    for start in np.arange(times[0], times[-1] - SHORTEST, EVERY):
        i = int(np.argmin(abs(moments - start)))
        inside = (moments > moments[i] + SHORTEST) & (moments < moments[i] + LONGEST)
        if inside.sum() < 3:
            continue
        found, alike = best_moment(pictures[i], moments[inside], pictures[inside])
        if found is None:
            continue
        period = found - moments[i]
        degrees = np.interp(found, times, angle) - np.interp(moments[i], times, angle)
        turns.append([run, moments[i], found, period, period * 360 / degrees, degrees, alike])
        print(f"  run {run}: {moments[i]:5.0f} s to {found:6.1f} s  period {period:6.1f} s  "
              f"live {period * 360 / degrees:6.1f} s  angle added {degrees:6.1f} degrees  alike {alike:.2f}")

for run in RUNS:
    of_run = np.array([t for t in turns if t[0] == run])
    if len(of_run):
        print(f"  run {run}: {len(of_run)} turns, real period {of_run[:, 3].min():.1f} to {of_run[:, 3].max():.1f} s "
              f"(mean {of_run[:, 3].mean():.1f}), live angle for one real turn {of_run[:, 5].mean():.1f} degrees "
              f"({of_run[:, 5].min():.1f} to {of_run[:, 5].max():.1f}), "
              f"so live periods read {100 * (360 / of_run[:, 5].mean() - 1):+.1f} %")
        summary += [[f"run {run}: turns checked", len(of_run)],
                    [f"run {run}: real period, mean (s)", f"{of_run[:, 3].mean():.1f}"],
                    [f"run {run}: real period, shortest (s)", f"{of_run[:, 3].min():.1f}"],
                    [f"run {run}: real period, longest (s)", f"{of_run[:, 3].max():.1f}"],
                    [f"run {run}: live period against real (%)", f"{100 * (360 / of_run[:, 5].mean() - 1):.1f}"]]

with open(RESULTS / "3e" / "3e_check_turns.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "start (s)", "same picture again (s)", "real period (s)", "live period (s)",
                "live angle for the turn (degrees)", "alike (1 = same)"])
    w.writerows([[t[0]] + [f"{v:.1f}" for v in t[1:6]] + [f"{t[6]:.2f}"] for t in turns])

# 3. Runs 2 and 3 against the first turn of run 1: how long did the same piece of surface take to pass?
times_1, angle_1, moments_1, pictures_1 = live[1]
first_turn = moments_1 < 440
against = []
print("\nRuns 2 and 3 against run 1")
for run, every in ((2, 10), (3, 40)):
    _, _, moments, pictures = live[run]
    for start in np.arange(moments[0], moments[-1], every):
        i = int(np.argmin(abs(moments - start)))
        found, alike = best_moment(pictures[i], moments_1[first_turn], pictures_1[first_turn])
        if found is not None:
            against.append([run, moments[i], found, alike])
            print(f"  run {run} at {moments[i]:5.0f} s looks like run 1 at {found:6.1f} s  alike {alike:.2f}")

with open(RESULTS / "3e" / "3e_check_against_run1.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "moment (s)", "same picture in run 1 (s)", "alike (1 = same)"])
    w.writerows([[a[0], f"{a[1]:.1f}", f"{a[2]:.1f}", f"{a[3]:.2f}"] for a in against])

# Run 2 stays inside one turn, so its first and last match give the two times directly
of_2 = [a for a in against if a[0] == 2]
took_2, took_1 = of_2[-1][1] - of_2[0][1], of_2[-1][2] - of_2[0][2]
print(f"\nThe surface that passed in {took_2:.0f} s in run 2 took {took_1:.0f} s in run 1, "
      f"so the Sun turned {took_1 / took_2:.2f} times as fast in run 2")

# The end of run 1: the surface between the last two matched moments, against the same surface one turn earlier
of_1 = [t for t in turns if t[0] == 1]
early, late = of_1[-2], of_1[-1]
print(f"End of run 1: the surface that passed in {late[1] - early[1]:.0f} s took {late[2] - early[2]:.0f} s "
      f"one turn later")
summary += [["run 2: time for its surface to pass (s)", f"{took_2:.0f}"],
            ["run 1: time for the same surface to pass (s)", f"{took_1:.0f}"],
            ["run 2: times as fast as run 1 there", f"{took_1 / took_2:.2f}"],
            ["end of run 1: time for its surface to pass one turn earlier (s)", f"{late[1] - early[1]:.0f}"],
            ["end of run 1: time for the same surface to pass (s)", f"{late[2] - early[2]:.0f}"]]
with open(RESULTS / "3e" / "3e_check_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["quantity", "value"])
    w.writerows(summary)
print("saved 3e_check_turns.csv, 3e_check_against_run1.csv and 3e_check_summary.csv in", RESULTS / "3e")
