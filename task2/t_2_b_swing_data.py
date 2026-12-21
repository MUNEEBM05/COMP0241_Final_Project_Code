import argparse
from pathlib import Path

from t_2_a_centroid import (
    get_centroid_from_ellipse,
    get_centroid_from_mass,
    get_centroid_from_coords    ,
    get_mask_sample,
    method_combined,   # re-exported by t_2_a_centroid (it sets up sys.path for seg_helios)
)
from mask_utils_ja import snip_video, save_snip
import cv2
import numpy as np

from t_2_b_swing_analysis import plot_trace, report_periods, run_header


def ellipse_centre(mask):
    """Wrap get_centroid_from_ellipse so it returns (x, y) like the others."""
    (x, y), _axes, _angle = get_centroid_from_ellipse(mask)
    return x, y


# Name -> centroid function, for choosing one from the command line
CENTROID_FNS = {
    "mass": get_centroid_from_mass,
    "ellipse": ellipse_centre,
    "coords": get_centroid_from_coords,
}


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


def save_trace(trace, out_path, settings):
    """Write the per-frame centroid trace to a CSV, with the run settings as # comment lines."""
    header = "\n".join(run_header(settings) + ["time_s,x_px,y_px"])
    np.savetxt(out_path, trace, delimiter=",", fmt="%.4f", header=header, comments="# ")
    print(f"saved {out_path}")


HERE = Path(__file__).resolve().parent
DEFAULT_VID = HERE.parent / "data/arducam/videos/Synced_videos/NEW/synced_bottom_ground_floor_25min.mp4"
# others:
#   ../../comp0241_data/vids_1202_processed/Video from side_0_100.mp4
#   ../../comp0241_data/vids_1202/Video from side.mp4
#   ../../comp0241_data/vids_1202_processed/vid_gf_20261211.mp4


def main(vid_path=DEFAULT_VID, centroid_fn="mass", frames_per_track=30, out_file=None, plot=True):
    """Track the centroid, then save the trace to out_file (CSV) and the swing periods
    alongside it as <out_file stem>_periods.txt.

    out_file defaults to swing_trace_<video>_<centroid_fn>_every<N>.csv in this script's folder.

    centroid_fn is a key of CENTROID_FNS ("mass", "ellipse", "coords").
    """
    #save_snip()
    vid_path = Path(vid_path)
    settings = {
        "vid_path": vid_path.resolve(),
        "centroid_fn": centroid_fn,
        "frames_per_track": frames_per_track,
    }

    trace = track_centroid(vid_path, centroid_fn=CENTROID_FNS[centroid_fn],
                           frames_per_track=frames_per_track)

    if out_file is None:
        out_file = HERE / f"swing_trace_{vid_path.stem}_{centroid_fn}_every{frames_per_track}.csv"
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    save_trace(trace, out_file, settings)
    report_periods(trace, out_file.with_name(f"{out_file.stem}_periods.txt"), settings=settings)

    if plot:
        plot_trace(trace)

    # mask = get_mask_sample()

    # mass_x, mass_y = get_centroid_from_mass(mask)
    # (ellipse_x, ellipse_y), axes, angle = get_centroid_from_ellipse(mask)

    # print(f"Mask centre of mass: x={mass_x:.1f}, y={mass_y:.1f}")
    # print(f"Ellipse centre: x={ellipse_x:.1f}, y={ellipse_y:.1f}")
    # print(f"Ellipse axes: {axes[0]:.1f} x {axes[1]:.1f} pixels")
    # print(f"Ellipse angle: {angle:.1f} degrees")


def parse_args():
    p = argparse.ArgumentParser(description="Track a swinging object's centroid and measure its swing period.")
    p.add_argument("vid_path", nargs="?", default=DEFAULT_VID, type=Path,
                   help="video to track (default: %(default)s)")
    p.add_argument("--centroid-fn", choices=CENTROID_FNS, default="mass",
                   help="how to find the centroid from the mask (default: %(default)s)")
    p.add_argument("--frames-per-track", type=int, default=30,
                   help="track every Nth frame (default: %(default)s)")
    p.add_argument("--out", type=Path, default=None,
                   help="output CSV file for the trace; the periods are saved next to it as "
                        "<name>_periods.txt (default: swing_trace_<video>_<fn>_every<N>.csv "
                        "in this script's folder)")
    p.add_argument("--no-plot", action="store_true", help="skip the matplotlib plot")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args.vid_path, args.centroid_fn, args.frames_per_track, args.out, plot=not args.no_plot)