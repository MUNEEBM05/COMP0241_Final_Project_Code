# Repo root = the folder one level above task3_rotation
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# All our Arducam videos
VIDEOS = REPO / "data" / "arducam" / "videos"

# 25-min single-camera video for 3b, 3c, 3d (real frame times are in the CSV: 27.9 fps, the header says 30.15)
ROTATION_VIDEO = VIDEOS / "rotation_25min" / "video_20261209_133305.mp4"
ROTATION_TIMES = VIDEOS / "rotation_25min" / "video_20261209_133305_times.csv"

# First synced pair (4 Dec, kept as a backup): the original folder and the folder for the cropped copies
OLD_SYNC = VIDEOS / "Synced_videos" / "OLD(OUDATED)"
SYNC_ORIGINAL = OLD_SYNC / "synced_bottom_side(NOT_CROPPED)"
SYNC_CROPPED = OLD_SYNC / "synced_bottom_side(CROPPED)"

# New synced pair (11 Dec): both 25-min recordings and their times CSVs, synced later from the CSV clock column
NEW_SYNC = VIDEOS / "Synced_videos" / "NEW"

# Bottom: Jamie, ground floor looking straight up, 10:59:00.511 to 11:24:00.443 (44,952 frames, about 30 fps)
NEW_BOTTOM_VIDEO = NEW_SYNC / "3f_bottom_ground_floor_25min.mp4"
NEW_BOTTOM_TIMES = NEW_SYNC / "3f_bottom_ground_floor_25min_times.csv"

# Side: Muneeb, 6th-floor balcony, 10:58:59.618 to 11:23:59.547 (43,222 frames, the mp4 header fps is wrong)
NEW_SIDE_VIDEO = NEW_SYNC / "3f_side_6th_floor_25min.mp4"
NEW_SIDE_TIMES = NEW_SYNC / "3f_side_6th_floor_25min_times.csv"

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

    for path in (ROTATION_VIDEO, ROTATION_TIMES, BOTTOM["file"], SIDE["file"],
                 NEW_BOTTOM_VIDEO, NEW_BOTTOM_TIMES, NEW_SIDE_VIDEO, NEW_SIDE_TIMES):
        print(path.exists(), path)