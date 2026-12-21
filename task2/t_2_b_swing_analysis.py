"""Analyse a centroid trace from t_2_b_swing_data: plot it and measure the swing periods.

A trace is an (N, 3) array of [time_s, x, y], with NaN x/y on frames with no centroid.
Run this file on a saved trace CSV to redo the analysis without re-tracking the video:
    python t_2_b_swing_analysis.py swing_trace_<name>.csv [--from-time S] [--to-time S]
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
import matplotlib.patheffects as pe
from matplotlib.widgets import CheckButtons
from scipy.optimize import least_squares
from scipy.signal import find_peaks


def run_header(settings):
    """Lines describing the run settings (a dict), for the top of each output file."""
    return [f"{k}: {v}" for k, v in settings.items()]


def load_trace(path):
    """Read a trace CSV written by save_trace. Returns (trace, settings dict)."""
    settings = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            key, sep, value = line[1:].strip().partition(": ")
            if sep:
                settings[key] = value
    trace = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    return trace, settings


def select_time_range(trace, from_time=None, to_time=None):
    """Rows of the trace with from_time <= time_s <= to_time (either bound may be None)."""
    t = trace[:, 0]
    keep = np.ones(len(t), bool)
    if from_time is not None:
        keep &= t >= from_time
    if to_time is not None:
        keep &= t <= to_time
    sel = trace[keep]
    if len(sel) < 3:
        raise ValueError(f"only {len(sel)} samples between time_s {from_time} and {to_time} "
                         f"(trace covers {t.min():.2f}-{t.max():.2f} s)")
    return sel


def fit_line(xs, ys):
    """Line of swing best fit through the centroid path, by total least squares (PCA).

    Unlike a y-on-x regression this treats x and y alike, so it works for a swing in any
    direction, including vertical. Returns (centre, direction, rms_perp): the mean point,
    a unit vector along the line (pointing towards +x, or +y if the line is vertical), and
    the RMS distance of the points from the line in pixels. NaN points are ignored.
    """
    ok = ~(np.isnan(xs) | np.isnan(ys))
    pts = np.c_[xs[ok], ys[ok]]
    centre = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - centre, full_matrices=False)
    direction = vt[0]
    main_axis = 0 if abs(direction[0]) >= abs(direction[1]) else 1
    if direction[main_axis] < 0:
        direction = -direction
    rms_perp = sv[1] / np.sqrt(len(pts)) if len(sv) > 1 else 0.0
    return centre, direction, rms_perp


def position_along_line(xs, ys, centre, direction):
    """Signed distance (pixels) of each point along the fitted line, measured from its centre.

    This combines x and y into one swing coordinate. NaN where the point is NaN."""
    return (xs - centre[0]) * direction[0] + (ys - centre[1]) * direction[1]


def line_extrema(t, s, min_sep=15.0):
    """Local maxima and minima of the position along the line, s.

    Returns ((max_times, max_values), (min_times, min_values)); see local_maxima."""
    max_t, max_s = local_maxima(t, s, min_sep)
    min_t, neg_s = local_maxima(t, -s, min_sep)
    return (max_t, max_s), (min_t, -neg_s)


def segment_velocity(t, s):
    """Velocity along the line (pixels/s) between each pair of consecutive samples.

    Length N-1; positive means moving towards the maximum end of the line (min -> max),
    negative towards the minimum end (max -> min). NaN if either sample is NaN."""
    return np.diff(s) / np.diff(t)


def offset_from_line(xs, ys, centre, direction):
    """Signed perpendicular distance (pixels) of each point from the fitted line."""
    return -(xs - centre[0]) * direction[1] + (ys - centre[1]) * direction[0]


def semi_ellipse(params, s):
    """Offset from the line p(s) of a semi-ellipse whose straight edge lies on the line.

    params = (s0, a, b): centre s0 on the line, semi-axis a along the line and b across
    it; b's sign gives the side of the line the half-ellipse bulges to. Its tips are on
    the line at s0 +/- a, so the two direction curves meet at the ends of the swing.
    Beyond the tips p is 0."""
    s0, a, b = params
    u = np.clip((s - s0) / a, -1.0, 1.0)
    return b * np.sqrt(1.0 - u ** 2)


def fit_semi_ellipse(s, p):
    """Least-squares semi-ellipse (s0, a, b) through points (s, p) in line coordinates.

    Starts from the ellipse spanning the 2nd-98th percentile range of s, for which b is a
    linear fit, then refines all three, keeping a within 0.5-1.5x of that starting span."""
    lo, hi = np.percentile(s, [2, 98])
    s0, a = (lo + hi) / 2, max((hi - lo) / 2, 1e-6)
    root = np.sqrt(1.0 - np.clip((s - s0) / a, -1, 1) ** 2)
    b = root @ p / (root @ root)
    result = least_squares(
        lambda q: semi_ellipse(q, s) - p, x0=[s0, a, b],
        bounds=([lo, 0.5 * a, -np.inf], [hi, 1.5 * a, np.inf]))
    return result.x


def fit_direction_curves(t, xs, ys, centre, direction):
    """Semi-ellipse curves of best fit through the points of each swing direction.

    Points at either end of a segment with positive velocity along the line (min -> max,
    the red segments) are fitted with one semi-ellipse, and those of the negative segments
    (max -> min, blue) with another (see fit_semi_ellipse). Both are in line coordinates,
    so this works for a swing in any direction. Returns {"min_to_max": params,
    "max_to_min": params}, each (s0, a, b), or None if there are too few points.
    """
    s = position_along_line(xs, ys, centre, direction)
    p = offset_from_line(xs, ys, centre, direction)
    v = segment_velocity(t, s)
    curves = {}
    for name, seg_mask in (("min_to_max", v > 0), ("max_to_min", v < 0)):
        use = np.zeros(len(s), bool)
        use[:-1] |= seg_mask        # start point of each segment
        use[1:] |= seg_mask         # end point of each segment
        use &= ~(np.isnan(s) | np.isnan(p))
        curves[name] = fit_semi_ellipse(s[use], p[use]) if use.sum() >= 3 else None
    return curves


def curve_points(params, centre, direction, n=200):
    """(x, y) image points along a semi-ellipse from fit_direction_curves, tip to tip."""
    s0, a, b = params
    angle = np.linspace(0, np.pi, n)          # parametric, so the tips are drawn smoothly
    s = s0 + a * np.cos(angle)
    p = b * np.sin(angle)
    normal = np.array([-direction[1], direction[0]])
    pts = centre + np.outer(s, direction) + np.outer(p, normal)
    return pts[:, 0], pts[:, 1]


def point_at_times(t, xs, ys, times):
    """(x, y) on the path at the given times, interpolated between valid samples."""
    ok = ~(np.isnan(xs) | np.isnan(ys))
    return np.interp(times, t[ok], xs[ok]), np.interp(times, t[ok], ys[ok])


def plot_trace(trace, min_sep=15.0):
    """Plot the centroid path coloured by velocity along the best-fit line, and the
    offsets from the mean (x, y and along the line) against time, with the line's maxima
    and minima marked on both."""
    if len(trace) == 0:
        return
    t, xs, ys = trace.T
    x_mean, y_mean = np.nanmean(xs), np.nanmean(ys)   # nanmean ignores frames with no centroid
    centre, direction, _ = fit_line(xs, ys)
    s = position_along_line(xs, ys, centre, direction)
    v = segment_velocity(t, s)
    (max_t, max_s), (min_t, min_s) = line_extrema(t, s, min_sep)

    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.subplots_adjust(left=0.17, right=0.97, wspace=0.3)

    # Each statistic drawn on the centroid path, as {toggle label: [artists]}
    layers = {}
    ax_xy.scatter(xs, ys, s=6, color="k", alpha=0.4, zorder=3)   # points: always shown

    # Path, one segment per pair of samples, coloured red (min -> max) or blue (max -> min)
    pts = np.c_[xs, ys]
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    ok = ~np.isnan(v)
    vlim = np.nanpercentile(np.abs(v), 98) or 1.0   # robust limit, so one jump doesn't wash out the colours
    lc = LineCollection(segs[ok], cmap="coolwarm", norm=Normalize(-vlim, vlim), linewidths=2.5,
                        label="velocity along swing best-fit line")
    lc.set_array(v[ok])
    ax_xy.add_collection(lc)
    plt.colorbar(lc, ax=ax_xy, label="velocity along swing best-fit line (px/s)\nred: min → max, blue: max → min")
    layers["Velocity path"] = [lc]

    ends = centre + np.outer([np.nanmin(s), np.nanmax(s)], direction)
    layers["Line of swing best fit"] = ax_xy.plot(ends[:, 0], ends[:, 1], "--", color="green", linewidth=3,
                                            label="line of swing best fit")
    curves = fit_direction_curves(t, xs, ys, centre, direction)
    layers["Direction curves"] = []
    for name, colour, label in (("min_to_max", "firebrick", "fit: min → max (red)"),
                                ("max_to_min", "royalblue", "fit: max → min (blue)")):
        if curves[name] is not None:
            layers["Direction curves"] += ax_xy.plot(
                *curve_points(curves[name], centre, direction),
                color=colour, linewidth=3, path_effects=[pe.withStroke(linewidth=5, foreground="k")],
                label=label, zorder=4)
    layers["Maxima / minima"] = (
        ax_xy.plot(*point_at_times(t, xs, ys, max_t), "^", color="darkred", markersize=8, label="line maxima")
        + ax_xy.plot(*point_at_times(t, xs, ys, min_t), "v", color="navy", markersize=8, label="line minima"))
    ax_xy.invert_yaxis()                        # image coordinates: y points down
    ax_xy.set(title="Centroid path (pixels)", xlabel="x", ylabel="y")
    ax_xy.set_aspect("equal")

    # Toggle buttons, left of the centroid path plot: tick any combination of statistics
    options = list(layers)
    check_ax = fig.add_axes([0.01, 0.35, 0.11, 0.3])
    check_ax.set_title("Show", fontsize=9)
    checks = CheckButtons(check_ax, options, actives=[True] * len(options))

    def update(_label=None):
        for name, on in zip(options, checks.get_status()):
            for a in layers[name]:
                a.set_visible(on)
        fig.canvas.draw_idle()

    checks.on_clicked(update)
    fig._checks = checks        # keep a reference, or the buttons stop responding
    update()

    ax_t.plot(t, xs - x_mean, label=f"x - mean ({x_mean:.1f})", color="royalblue", linewidth=2)
    ax_t.plot(t, ys - y_mean, label=f"y - mean ({y_mean:.1f})", color="darkorange", linewidth=2)
    ax_t.plot(t, s, color="green", label="along swing best-fit line")
    ax_t.plot(max_t, max_s, "^", color="darkred", label="line maxima")
    ax_t.plot(min_t, min_s, "v", color="navy", label="line minima")
    ax_t.axhline(0, color="grey", linewidth=0.8)
    ax_t.set(title="Centroid relative to mean vs time", xlabel="time (s)", ylabel="offset (pixels)")
    ax_t.legend(fontsize=8)
    plt.show()


def local_maxima(t, v, min_sep=15.0, prom_frac=0.5):
    """Times and values of the local maxima of v, at most one in any min_sep-second window.

    Candidates are local maxima that stand out from their surroundings by at least
    prom_frac * amplitude (amplitude = half the 5th-95th percentile range), so noise bumps
    near the bottom of a swing don't count. They are taken highest first, and a candidate
    is dropped if a higher one already kept lies within min_sep seconds of it, so within
    any min_sep window only the biggest peak survives. Each peak time is refined with a
    parabola through the peak sample and its neighbours. NaN samples are skipped."""
    ok = ~np.isnan(v)
    t, v = t[ok], v[ok]
    amp = (np.percentile(v, 95) - np.percentile(v, 5)) / 2
    cand, _ = find_peaks(v, prominence=prom_frac * amp)
    kept = []
    for i in cand[np.argsort(v[cand])[::-1]]:   # highest first
        if all(abs(t[i] - t[j]) >= min_sep for j in kept):
            kept.append(i)
    kept = np.sort(np.array(kept, dtype=int))

    times, peaks = [], []
    for i in kept:
        ti, vi = t[i], v[i]
        a, b, c = v[i - 1], v[i], v[i + 1]      # find_peaks never returns the first/last sample
        denom = a - 2 * b + c
        if denom < 0:                            # vertex of the parabola through the 3 samples
            off = 0.5 * (a - c) / denom          # in samples, within +/-0.5
            ti = t[i] + off * (t[i + 1] - t[i - 1]) / 2
            vi = b - 0.25 * (a - c) * off
        times.append(ti); peaks.append(vi)
    return np.array(times), np.array(peaks)


def report_periods(trace, out_path, min_sep=15.0, settings=None):
    """Write the time between successive local maxima, for x and for y, to a text file (and print it)."""
    t, xs, ys = trace.T
    n_missing = int(np.isnan(xs).sum())
    lines = run_header(settings or {}) + [
             "",
             f"Oscillation periods: time between successive local maxima (at most one per {min_sep:g} s)",
             f"{len(t)} samples ({n_missing} without a centroid), dt = {np.median(np.diff(t)):.3f} s", ""]

    centre, direction, rms_perp = fit_line(xs, ys)
    s = position_along_line(xs, ys, centre, direction)
    (max_t, max_s), (min_t, min_s) = line_extrema(t, s, min_sep)
    angle = np.degrees(np.arctan2(direction[1], direction[0]))
    lines += ["Line of swing best fit (total least squares):",
              f"   centre ({centre[0]:.1f}, {centre[1]:.1f}) px, direction ({direction[0]:.3f}, {direction[1]:.3f}), "
              f"angle {angle:.1f} deg from +x (image y points down)",
              f"   swing range along swing best-fit line {np.nanmax(s) - np.nanmin(s):.1f} px, "
              f"RMS distance from line {rms_perp:.1f} px", ""]
    lines.append("Semi-ellipses of best fit per swing direction, in line coordinates (px): "
                 "centre s0 on the line, semi-axes a along the line and b across it (sign = side)")
    for name, params in fit_direction_curves(t, xs, ys, centre, direction).items():
        desc = ("too few points" if params is None
                else "s0 {:.3f}, a {:.3f}, b {:.3f}".format(*params))
        lines.append(f"   {name}: {desc}")
    lines.append("")

    # (name, times, values, reference): amplitude = |value - reference|, the distance of each
    # extremum from the mean position (s is already measured from the line's centre, the mean)
    series = [("x maxima", *local_maxima(t, xs, min_sep), np.nanmean(xs)),
              ("y maxima", *local_maxima(t, ys, min_sep), np.nanmean(ys)),
              ("along-line maxima", max_t, max_s, 0.0),
              ("along-line minima", min_t, min_s, 0.0)]
    for name, times, peaks, ref in series:
        periods = np.diff(times)
        amps = np.abs(peaks - ref)
        lines.append(f"{name}: {len(times)} extrema, {len(periods)} periods")
        if len(periods):
            lines.append(f"   period:    mean {periods.mean():.3f} s, std {periods.std():.3f} s, "
                         f"min {periods.min():.3f} s, max {periods.max():.3f} s")
        if len(amps):
            lines.append(f"   amplitude: mean {amps.mean():.3f} px, std {amps.std():.3f} px, "
                         f"min {amps.min():.3f} px, max {amps.max():.3f} px "
                         f"(|value - {ref:.1f}|, all {len(amps)} extrema)")
        lines.append(f"   {'cycle':>5} {'start_s':>9} {'end_s':>9} {'period_s':>9} {'value_px':>9} {'amp_px':>9}")
        for k, p in enumerate(periods, 1):
            lines.append(f"   {k:5d} {times[k - 1]:9.3f} {times[k]:9.3f} {p:9.3f} {peaks[k]:9.1f} {amps[k]:9.3f}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    Path(out_path).write_text(text, encoding="utf-8")
    print(f"saved {out_path}")


def main(trace_path, min_sep=15.0, plot=True, from_time=None, to_time=None):
    """Re-analyse a saved trace CSV; the period report is written next to it.

    from_time / to_time (seconds, matching the time_s column) limit the analysis to that
    part of the trace; leave either as None for the start / end of the trace."""
    trace_path = Path(trace_path)
    trace, settings = load_trace(trace_path)
    if from_time is not None or to_time is not None:
        n_all = len(trace)
        trace = select_time_range(trace, from_time, to_time)
        settings["time_range_s"] = (f"{trace[0, 0]:.3f} to {trace[-1, 0]:.3f} "
                                    f"(from_time {from_time}, to_time {to_time}; "
                                    f"{len(trace)} of {n_all} samples)")
        print(f"time range: {settings['time_range_s']}")
    out_name = trace_path.name.replace("swing_trace_", "swing_periods_", 1)
    out_stem = Path(out_name).stem
    if from_time is not None or to_time is not None:
        lo = "start" if from_time is None else f"{from_time:g}"
        hi = "end" if to_time is None else f"{to_time:g}"
        out_stem += f"_t{lo}-{hi}"
    out_path = trace_path.with_name(out_stem + ".txt")
    report_periods(trace, out_path, min_sep=min_sep, settings=settings)
    if plot:
        plot_trace(trace, min_sep=min_sep)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot a saved centroid trace and measure its swing periods.")
    p.add_argument("trace_path", type=Path, help="trace CSV written by t_2_b_swing_data.py")
    p.add_argument("--min-sep", type=float, default=15.0,
                   help="at most one maximum per this many seconds (default: %(default)s)")
    p.add_argument("--from-time", type=float, default=None,
                   help="only use samples with time_s >= this (default: start of trace)")
    p.add_argument("--to-time", type=float, default=None,
                   help="only use samples with time_s <= this (default: end of trace)")
    p.add_argument("--no-plot", action="store_true", help="skip the matplotlib plot")
    args = p.parse_args()
    if (args.from_time is not None and args.to_time is not None
            and args.from_time >= args.to_time):
        p.error("--from-time must be less than --to-time")
    main(args.trace_path, args.min_sep, plot=not args.no_plot,
         from_time=args.from_time, to_time=args.to_time)
