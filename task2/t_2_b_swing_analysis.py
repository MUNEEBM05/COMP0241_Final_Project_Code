"""Analyse a centroid trace from t_2_b_swing_data: plot it and measure the swing periods.

A trace is an (N, 3) array of [time_s, x, y], with NaN x/y on frames with no centroid.
Run this file on a saved trace CSV to redo the analysis without re-tracking the video:
    python t_2_b_swing_analysis.py swing_trace_<name>.csv
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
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
    for name, v in (("x", xs), ("y", ys)):
        times, peaks = local_maxima(t, v, min_sep)
        periods = np.diff(times)
        lines.append(f"{name}: {len(times)} maxima, {len(periods)} periods")
        if len(periods):
            lines.append(f"   mean {periods.mean():.3f} s, std {periods.std():.3f} s, "
                         f"min {periods.min():.3f} s, max {periods.max():.3f} s")
        lines.append(f"   {'cycle':>5} {'start_s':>9} {'end_s':>9} {'period_s':>9} {'peak_px':>9}")
        for k, p in enumerate(periods, 1):
            lines.append(f"   {k:5d} {times[k - 1]:9.3f} {times[k]:9.3f} {p:9.3f} {peaks[k]:9.1f}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    Path(out_path).write_text(text, encoding="utf-8")
    print(f"saved {out_path}")


def main(trace_path, min_sep=15.0, plot=True):
    """Re-analyse a saved trace CSV; the period report is written next to it."""
    trace_path = Path(trace_path)
    trace, settings = load_trace(trace_path)
    out_name = trace_path.name.replace("swing_trace_", "swing_periods_", 1)
    out_path = trace_path.with_name(Path(out_name).with_suffix(".txt").name)
    report_periods(trace, out_path, min_sep=min_sep, settings=settings)
    if plot:
        plot_trace(trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot a saved centroid trace and measure its swing periods.")
    p.add_argument("trace_path", type=Path, help="trace CSV written by t_2_b_swing_data.py")
    p.add_argument("--min-sep", type=float, default=15.0,
                   help="at most one maximum per this many seconds (default: %(default)s)")
    p.add_argument("--no-plot", action="store_true", help="skip the matplotlib plot")
    args = p.parse_args()
    main(args.trace_path, args.min_sep, plot=not args.no_plot)
