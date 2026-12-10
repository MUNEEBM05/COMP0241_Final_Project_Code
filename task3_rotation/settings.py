# Repo root = the folder one level above task3_rotation
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# All our Arducam videos
VIDEOS = REPO / "data" / "arducam" / "videos"

# 25-min single-camera video for 3b, 3c, 3d (real frame times are in the CSV: 27.9 fps, the header says 30.15)
ROTATION_VIDEO = VIDEOS / "rotation_25min" / "video_20261209_133305.mp4"
ROTATION_TIMES = VIDEOS / "rotation_25min" / "video_20261209_133305_times.csv"

# Synced pair for 3f: the original folder and the folder for the cropped copies
SYNC_ORIGINAL = VIDEOS / "synced_bottom_side(NOT_CROPPED)"
SYNC_CROPPED = VIDEOS / "synced_bottom_side(CROPPED)"

# Times in seconds of each original video, shared window 14:48:03 to 14:56:08 (485 s), skip = phone in view
BOTTOM = {
    "file": SYNC_ORIGINAL / "Video from bottom.mp4",
    "clock_at_0s": "14:46:33",
    "use_from": 90,
    "use_to": 575,
    "skip": [(506, 511)],
}

SIDE = {
    "file": SYNC_ORIGINAL / "Video from side.mp4",
    "clock_at_0s": "14:47:23",
    "use_from": 40,
    "use_to": 525,
    "skip": [(447, 467)],
}

# Quick self-check: run this file and every line should start with True
if __name__ == "__main__":

    for path in (ROTATION_VIDEO, ROTATION_TIMES, BOTTOM["file"], SIDE["file"]):
        print(path.exists(), path)