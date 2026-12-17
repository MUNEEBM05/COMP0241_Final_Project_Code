# 3b: step through a 25-min video with each frame's REAL time from the CSV, and mark when a feature comes back
#
# Run from the repo root:
#     python task3_rotation/manual_marking/manual_period.py synced_side feature1    # 11 Dec synced side view (main 3b result)
#     python task3_rotation/manual_marking/manual_period.py synced_bottom feature1  # 11 Dec synced bottom view (same turns, other laptop)
#     python task3_rotation/manual_marking/manual_period.py solo_ground feature1    # 9 Dec solo video (between-days check)
# Marks are saved to task3_rotation/results/3b/3b_marks_<video>_<name>.csv
import csv
import sys
from bisect import bisect_left
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # task3_rotation/, where settings.py lives
from settings import (REPO, SOLO_TIMES, SOLO_VIDEO, SYNCED_BOTTOM_TIMES, SYNCED_BOTTOM_VIDEO, SYNCED_SIDE_TIMES,
                      SYNCED_SIDE_VIDEO)

# Which video, and a name for this feature, from the command line
VIDEOS = {"synced_side": (SYNCED_SIDE_VIDEO, SYNCED_SIDE_TIMES), "solo_ground": (SOLO_VIDEO, SOLO_TIMES),
          "synced_bottom": (SYNCED_BOTTOM_VIDEO, SYNCED_BOTTOM_TIMES)}
if len(sys.argv) != 3 or sys.argv[1] not in VIDEOS:
    sys.exit("Use: python task3_rotation/manual_marking/manual_period.py <synced_side|synced_bottom|solo_ground> <feature name>")
video_name, feature = sys.argv[1], sys.argv[2]
video_path, times_path = VIDEOS[video_name]

# Real time and clock of every frame, from the CSV the recorder wrote (the video's own frame rate is wrong)
with open(times_path) as f:
    rows = list(csv.DictReader(f))
times = [float(r["seconds"]) for r in rows]
clocks = [r["clock"] for r in rows]

# Open the video and check it has as many frames as the CSV has rows
cap = cv2.VideoCapture(str(video_path))
last = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(times)) - 1
print("video:", video_path.name, " frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), " CSV rows:", len(times))

# Marks are saved here (small, so it is committed as evidence for the report)
out_file = REPO / "task3_rotation" / "results" / "3b" / f"3b_marks_{video_name}_{feature}.csv"
out_file.parent.mkdir(exist_ok=True)

# Vertical reference line in full-size pixels: click on the Sun to move it
line_x = [640]


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        line_x[0] = int(x * 1280 / 960)


cv2.namedWindow("3b manual period")
cv2.setMouseCallback("3b manual period", on_click)

# Keys: d/a = 1 frame, l/j = 10 s, o/u = 1 min. Jumps are in real seconds (the frame rate is not constant)
frame_steps = {ord("d"): 1, ord("a"): -1}
second_jumps = {ord("l"): 10, ord("j"): -10, ord("o"): 60, ord("u"): -60}

frame_no, shown, playing, marks = 0, -1, False, []
while True:

    # Read a new frame only when the position changed, and seek only when we jumped
    if frame_no != shown:
        if frame_no != int(cap.get(cv2.CAP_PROP_POS_FRAMES)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, frame = cap.read()
        shown = frame_no

    # Smaller copy with the reference line and the real time on it
    view = cv2.resize(frame, (960, 600))
    x = int(line_x[0] * 960 / 1280)
    cv2.line(view, (x, 0), (x, 599), (0, 255, 0), 1)
    info = f"{video_name}  frame {frame_no}  real {times[frame_no]:.2f} s  clock {clocks[frame_no]}  marks {len(marks)}"
    cv2.putText(view, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("3b manual period", view)

    # SPACE play/pause, m mark this frame, q save and quit, other keys move
    key = cv2.waitKey(30) & 0xFF
    if key == ord("q"):
        break

    if key == ord(" "):
        playing = not playing

    if key == ord("m"):
        marks.append(frame_no)
        print(f"mark {len(marks)}: frame {frame_no}, {times[frame_no]:.2f} s, clock {clocks[frame_no]}")

    # Move: a jump in seconds goes to the frame nearest that real time, otherwise one frame (or one while playing)
    if key in second_jumps:
        frame_no = bisect_left(times, times[frame_no] + second_jumps[key])
    else:
        frame_no += frame_steps.get(key, 1 if playing else 0)
    frame_no = max(0, min(frame_no, last))

cap.release()
cv2.destroyAllWindows()

# Save every mark with its real time and the period since the mark before
with open(out_file, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["mark", "frame", "seconds", "clock", "period_s"])
    for i, fr in enumerate(marks):
        period = f"{times[fr] - times[marks[i - 1]]:.2f}" if i > 0 else ""
        w.writerow([i + 1, fr, f"{times[fr]:.2f}", clocks[fr], period])
        print(f"mark {i + 1}: {times[fr]:.2f} s  period {period}")

print("saved", out_file)
