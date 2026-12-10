# OpenCV reads and writes the videos, the windows come from settings.py
import cv2

from settings import BOTTOM, SIDE, SYNC_CROPPED


def crop(video, out_path):

    # Open the original and read its frame rate and size
    cap = cv2.VideoCapture(str(video["file"]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    # First frame to keep and how many to copy
    start = round(video["use_from"] * fps)
    count = round((video["use_to"] - video["use_from"]) * fps)

    # Skip to the start by stepping through frames one by one, which always lands on the exact frame
    for _ in range(start):
        cap.grab()

    # Writer with the same frame rate and size as the original
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    # Copy frame by frame, stop early if the video runs out
    written = 0
    for _ in range(count):

        ok, frame = cap.read()
        if not ok:
            break

        out.write(frame)
        written += 1

        # Progress, because each video takes a few minutes
        if written % 1000 == 0:
            print(f"  {out_path.name}: {written}/{count}")

    cap.release()
    out.release()
    return written


if __name__ == "__main__":

    # Make the CROPPED folder if it is not there yet
    SYNC_CROPPED.mkdir(exist_ok=True)

    # Crop both videos to the same clock window
    n_bottom = crop(BOTTOM, SYNC_CROPPED / "bottom_cropped.mp4")
    n_side = crop(SIDE, SYNC_CROPPED / "side_cropped.mp4")
    print("frames written: bottom", n_bottom, "side", n_side)

    # Check: reopen both outputs, the counts should match (about 15,500 each)
    for name in ("bottom_cropped.mp4", "side_cropped.mp4"):
        cap = cv2.VideoCapture(str(SYNC_CROPPED / name))
        print(name, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "frames at", round(cap.get(cv2.CAP_PROP_FPS), 2), "fps")
        cap.release()