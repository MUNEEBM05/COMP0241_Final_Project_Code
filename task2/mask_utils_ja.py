from pathlib import Path
import sys
import cv2

segmentation_dir = Path(
    r"C:/Users/jamie/COMP0241_Final_Project_Code/Helios_Segmentation"
)
sys.path.insert(0, str(segmentation_dir))
from seg_helios import method_combined


def snip_video(path, from_seconds, to_seconds):
    """Yield frames between from_seconds and to_seconds."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, int(round(from_seconds * fps)))
    end = min(total, int(round(to_seconds * fps)))
    if start >= end:
        cap.release()
        raise ValueError(f"Empty range: {from_seconds}s-{to_seconds}s (video is {total / fps:.2f}s)")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        for _ in range(end - start):
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
    finally:
        cap.release()

def decimate_video(path, every_n_frames, out_path=None, out_fps=None):
    """Write a new video made of one frame from every `every_n_frames` frames of `path`.

    Keeps frames 0, n, 2n, ... . By default the new video plays at fps / n, so it lasts as
    long as the original and a frame's time in it (index / fps) is still its real time,
    e.g. for track_centroid. Pass out_fps to choose the frame rate yourself (keeping the
    original fps gives a time-lapse n times faster).
    out_path defaults to "<name>_every<n>.mp4" next to the input. Returns out_path.
    """
    if every_n_frames < 1:
        raise ValueError("every_n_frames must be at least 1")
    path = Path(path)
    if out_path is None:
        out_path = path.with_name(f"{path.stem}_every{every_n_frames}.mp4")
    out_path = Path(out_path)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if out_fps is None:
        out_fps = fps / every_n_frames

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise OSError(f"Could not open video for writing: {out_path}")

    i = written = 0
    try:
        while True:
            if i % every_n_frames:
                if not cap.grab():          # skipped frame: advance without decoding
                    break
            else:
                ret, frame = cap.read()
                if not ret:
                    break
                writer.write(frame)
                written += 1
            i += 1
    finally:
        cap.release()
        writer.release()

    print(f"saved {out_path}: {written} of {i} frames, {out_fps:.3f} fps")
    return out_path


def save_snip():

    here = Path(__file__).resolve().parent
    # vids_dir = here / "../../comp0241_data/vids_1202"
    # vids_dir_out = here / "../../comp0241_data/vids_1202_processed"
    # vid_name = "Video from bottom.mp4"
    # vid_name_out = "Video from bottom_100_500.mp4"
    vids_dir = here / "../../comp0241_data/vids_1202"
    vids_dir_out = here / "../../comp0241_data/vids_1202_processed"
    vid_name = "3f_side_6th_floor_25min.mp4"
    vid_name_out = "3f_side_6th_floor_25min_every_2s.mp4"
    vid_path = vids_dir / vid_name
    vid_path_out = vids_dir_out / vid_name_out

    path, out_path, from_seconds, to_seconds, every_n_frames = vid_path, vid_path_out, 100, 500, 60

    decimate_video(path, every_n_frames, out_path, out_fps=32)

#     cap = cv2.VideoCapture(str(path))
#     if not cap.isOpened():
#         raise FileNotFoundError(f"Could not open video: {path}")
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#     h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#     cap.release()

#     Path(out_path).parent.mkdir(parents=True, exist_ok=True)
#     writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
#     for frame in snip_video(path, from_seconds, to_seconds):
#         writer.write(frame)
#     writer.release()


if __name__ == "__main__":
    input_dir = segmentation_dir / "Helios"
    image_name = "WIN_20261130_14_23_49_Pro.jpg"
    image_path = input_dir / image_name


    output_dir = segmentation_dir / "masks_ja"
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    # method_combined is a function from the seg_helios module that
    # performs segmentation on the input image and returns a mask.
    mask = method_combined(image)
    output_path = output_dir / f"{image_path.stem}.png"

    if not cv2.imwrite(str(output_path), mask):
        raise OSError(f"Could not save mask: {output_path}")

    print(f"Mask saved to: {output_path}")
