# Repo root = the folder one level above task3_rotation
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# All our Arducam videos
VIDEOS = REPO / "data" / "arducam" / "videos"

# Solo 25-min video (9 Dec, one camera on its own): ground floor looking up at an angle. The 3b check between days
# (real frame times are in the CSV: 27.9 fps, the header says 30.15)
SOLO_VIDEO = VIDEOS / "rotation_25min" / "solo_ground_angled_25min.mp4"
SOLO_TIMES = VIDEOS / "rotation_25min" / "solo_ground_angled_25min_times.csv"

# First synced pair (4 Dec, kept as a backup): the original folder and the folder for the cropped copies
OLD_SYNC = VIDEOS / "Synced_videos" / "OLD(OUDATED)"
SYNC_ORIGINAL = OLD_SYNC / "synced_bottom_side(NOT_CROPPED)"
SYNC_CROPPED = OLD_SYNC / "synced_bottom_side(CROPPED)"

# Synced pair (11 Dec): both 25-min recordings and their times CSVs, synced from the CSV clock column
NEW_SYNC = VIDEOS / "Synced_videos" / "NEW"

# Synced bottom: Jamie, ground floor looking straight up, 10:59:00.511 to 11:24:00.443 (44,952 frames, about 30 fps)
SYNCED_BOTTOM_VIDEO = NEW_SYNC / "synced_bottom_ground_floor_25min.mp4"
SYNCED_BOTTOM_TIMES = NEW_SYNC / "synced_bottom_ground_floor_25min_times.csv"

# Synced side: Muneeb, 6th-floor balcony, 10:58:59.618 to 11:23:59.547 (43,222 frames, the mp4 header fps is wrong).
# The main video for 3b, 3c and 3d, and the side half of 3f
SYNCED_SIDE_VIDEO = NEW_SYNC / "synced_side_6th_floor_25min.mp4"
SYNCED_SIDE_TIMES = NEW_SYNC / "synced_side_6th_floor_25min_times.csv"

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

    for path in (SOLO_VIDEO, SOLO_TIMES, BOTTOM["file"], SIDE["file"],
                 SYNCED_BOTTOM_VIDEO, SYNCED_BOTTOM_TIMES, SYNCED_SIDE_VIDEO, SYNCED_SIDE_TIMES):
        print(path.exists(), path)