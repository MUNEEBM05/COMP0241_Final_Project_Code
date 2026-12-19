"""Plot the points of latitude from a circles file, with their best-fit ellipse.

    python t_4_a_plot_latitude.py CIRCLES.csv [OUT.png] [nomirror] [nogui]

    CIRCLES.csv  file written by save_circles (e.g. by t_4_a_create_slices_radial.py)
    OUT.png      optional: save the chart to this file
    nomirror     don't add the mirrored points (a + 180 degrees)
    nogui        don't open the chart window (use with OUT.png)

For each circle: x = radius * cos(angle_deg), y = radius * sin(angle_deg); the best-fit ellipse through the
points is drawn on the same chart (see plot_latitude_measure in t_4_a_lidar_utils.py).
"""
import argparse

from t_4_a_lidar_utils import plot_latitude_measure


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("circles_file", help="CSV written by save_circles")
    ap.add_argument("extra", nargs="*", help="optional OUT.png, nomirror, nogui")
    a = ap.parse_args(argv)
    flags = {e.lower() for e in a.extra if e.lower() in ("nomirror", "nogui")}
    pngs = [e for e in a.extra if e.lower().endswith(".png")]
    unknown = [e for e in a.extra if e.lower() not in flags and e not in pngs]
    if unknown or len(pngs) > 1:
        ap.error(f"unexpected arguments: {' '.join(unknown or pngs)}")
    return plot_latitude_measure(a.circles_file, mirror="nomirror" not in flags,
                                 out_png=pngs[0] if pngs else None, show="nogui" not in flags)


if __name__ == "__main__":
    main()
