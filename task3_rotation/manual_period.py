# 3b: step through the 25-min video with each frame's REAL time from the CSV, and mark when a feature comes back
import csv

import cv2

from settings import REPO, ROTATION_TIMES, ROTATION_VIDEO

# Real time and clock of every frame, from the CSV the recorder wrote (the video's own frame rate is wrong)
with open(ROTATION_TIMES) as f:
    rows = list(csv.DictReader(f))
times = [float(r["seconds"]) for r in rows]
clocks = [r["clock"] for r in rows]

# Open the video and check it has as many frames as the CSV has rows
cap = cv2.VideoCapture(str(ROTATION_VIDEO))
last = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(times)) - 1
print("video frames:", int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), " CSV rows:", len(times))

# Marks are saved here (small, so it is committed as evidence for the report)
out_file = REPO / "task3_rotation" / "results" / "3b_manual_marks.csv"
out_file.parent.mkdir(exist_ok=True)

# Vertical reference line in full-size pixels: click on the Sun to move it
line_x = [640]


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        line_x[0] = int(x * 1280 / 960)


cv2.namedWindow("3b manual period")
cv2.setMouseCallback("3b manual period", on_click)

# Keys: d/a = 1 frame, l/j = 10 s, o/u = 1 min (at about 27.9 frames per second)
jumps = {ord("d"): 1, ord("a"): -1, ord("l"): 279, ord("j"): -279, ord("o"): 1674, ord("u"): -1674}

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
    info = f"frame {frame_no}  real {times[frame_no]:.2f} s  clock {clocks[frame_no]}  marks {len(marks)}"
    cv2.putText(view, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("3b manual period", view)

    # SPACE play/pause, m mark this frame, q save and quit, other keys from the jumps table
    key = cv2.waitKey(30) & 0xFF
    if key == ord("q"):
        break

    if key == ord(" "):
        playing = not playing

    if key == ord("m"):
        marks.append(frame_no)
        print(f"mark {len(marks)}: frame {frame_no}, {times[frame_no]:.2f} s, clock {clocks[frame_no]}")

    # Move: one frame on while playing, or the chosen jump, kept inside the video
    frame_no += jumps.get(key, 1 if playing else 0)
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