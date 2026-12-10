from pathlib import Path

from centroid_ja import (
    get_centroid_from_ellipse,
    get_centroid_from_mass,
    get_centroid_from_coords    ,
    get_mask_sample,
    method_combined,   # re-exported by centroid_ja (it sets up sys.path for seg_helios)
)
from mask_utils_ja import snip_video, save_snip
import cv2
import numpy as np
import matplotlib.pyplot as plt


def ellipse_centre(mask):
    """Wrap get_centroid_from_ellipse so it returns (x, y) like the others."""
    (x, y), _axes, _angle = get_centroid_from_ellipse(mask)
    return x, y


def track_centroid(path, centroid_fn=get_centroid_from_mass, frames_per_track=1):
    """Collect the centroid of every `frames_per_track`-th frame in a (pre-snipped) video.

    frames_per_track=1 tracks every frame, 2 every other frame, 5 every fifth, etc.
    Returns a (N, 3) array of [time_s, x, y]; x and y are NaN on frames
    where no centroid could be found. Times are from the start of the video.
    """
    if frames_per_track < 1:
        raise ValueError("frames_per_track must be at least 1")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)

    trace = []          # [(t, x, y), ...]
    i = -1
    try:
        while True:
            i += 1
            if i % frames_per_track:
                # Skipped frame: grab() advances without decoding the image (cheap)
                if not cap.grab():
                    break
                continue
            ret, frame = cap.read()
            if not ret:
                break
            t = i / fps
            mask = method_combined(frame)

            if i % 100 == 0:
                print(f"frame {i} / {cap.get(cv2.CAP_PROP_FRAME_COUNT)} ({t:.1f}s)")

            try:
                x, y = centroid_fn(mask)
            except ValueError:          # empty mask / failed ellipse fit
                x, y = np.nan, np.nan
            trace.append((t, x, y))
    finally:
        cap.release()

    return np.array(trace, dtype=float)


def draw_frame(mask, trace_pixels, t):
    """Return a BGR image of the mask with the trace and latest centroid drawn on."""
    vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if mask.ndim == 2 else mask.copy()
    if len(trace_pixels) > 1:
        cv2.polylines(vis, [np.array(trace_pixels, np.int32)], False, (0, 255, 255), 2)
    if trace_pixels:
        cv2.drawMarker(vis, trace_pixels[-1], (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    cv2.putText(vis, f"t={t:.2f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    return vis


def show_frame(mask, trace_pixels, t, delay_ms=1, max_size=800):
    """Display one annotated frame. Returns False if the user pressed q."""
    vis = draw_frame(mask, trace_pixels, t)
    scale = max_size / max(vis.shape[:2])   # downscale so large frames fit on screen
    if scale < 1:
        vis = cv2.resize(vis, None, fx=scale, fy=scale)
    cv2.imshow("mask + centroid", vis)
    return cv2.waitKey(delay_ms) & 0xFF != ord("q")


def plot_trace(trace):
    """Plot the centroid path in the image, and x/y relative to their mean against time."""
    if len(trace) == 0:
        return
    t, xs, ys = trace.T
    x_mean, y_mean = np.nanmean(xs), np.nanmean(ys)   # nanmean ignores frames with no centroid
    _, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(12, 5))
    ax_xy.plot(xs, ys, "-o", markersize=3)
    ax_xy.invert_yaxis()                        # image coordinates: y points down
    ax_xy.set(title="Centroid path (pixels)", xlabel="x", ylabel="y")
    ax_xy.set_aspect("equal")
    ax_t.plot(t, xs - x_mean, label=f"x - mean ({x_mean:.1f})")
    ax_t.plot(t, ys - y_mean, label=f"y - mean ({y_mean:.1f})")
    ax_t.axhline(0, color="grey", linewidth=0.8)
    ax_t.set(title="Centroid relative to mean vs time", xlabel="time (s)", ylabel="offset (pixels)")
    ax_t.legend()
    plt.tight_layout()
    plt.show()


def main():
    #save_snip()

    here = Path(__file__).resolve().parent
    #vid_path = here / "../../comp0241_data/vids_1202_processed/Video from side_0_100.mp4"
    #vid_path = here / "../../comp0241_data/vids_1202/Video from side.mp4"
    vid_path = here / "../../comp0241_data/vids_1202_processed/Video from bottom_100_500.mp4"

    trace = track_centroid(vid_path, centroid_fn=get_centroid_from_mass,frames_per_track=30)
    plot_trace(trace)

    # or: centroid_fn=ellipse_centre / get_centroid_from_coords
    print(f"{len(trace)} frames, {np.isnan(trace[:, 1]).sum()} without a centroid")

    # mask = get_mask_sample()

    # mass_x, mass_y = get_centroid_from_mass(mask)
    # (ellipse_x, ellipse_y), axes, angle = get_centroid_from_ellipse(mask)

    # print(f"Mask centre of mass: x={mass_x:.1f}, y={mass_y:.1f}")
    # print(f"Ellipse centre: x={ellipse_x:.1f}, y={ellipse_y:.1f}")
    # print(f"Ellipse axes: {axes[0]:.1f} x {axes[1]:.1f} pixels")
    # print(f"Ellipse angle: {angle:.1f} degrees")


if __name__ == "__main__":
    main()