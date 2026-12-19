"""Fit a curve and a circle to a point cloud, in 2-D, and report the circle's radius.

    python lidar_utils_curve_ja.py CLOUD.pcd [x0 x1 y0 y1 z0 z1] [plane=xy|xz|yz|pca] [deg=3]

The 3-D points are first projected onto a plane:
    xy  - top-down view, drop z (default: a horizontal lidar sees a pole/ball/cylinder as an arc here)
    xz, yz - side views
    pca - the best-fit plane through the points (good for a single scan line in any orientation)
Optional six numbers crop the cloud to a box first (see lidar_utils_box_ja.py), to keep only the object.

Then in 2-D:
    curve  - polynomial of degree `deg` fitted along the points' main direction (works for arcs that
             would not be a function y = f(x) in the original axes)
    circle - least-squares circle: algebraic (Kasa) fit as a start, refined by minimising the
             geometric distance of every point to the circle. The radius is in the cloud's units.
"""
import re
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

# the box utilities live in task2 (task2 is a sibling folder of task4)
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "task2"))
from t_2_c_lidar_utils_box_ja import crop_pcd, load_pcd  # noqa: E402

PLANES = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}


def project_2d(points, plane="xy"):
    """(N, 3) points -> (N, 2) points and axis labels. plane is xy / xz / yz or pca."""
    if plane in PLANES:
        i, j = PLANES[plane]
        return points[:, [i, j]], ("xyz"[i], "xyz"[j])
    if plane == "pca":
        centred = points - points.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)
        return centred @ vt[:2].T, ("pca axis 1", "pca axis 2")
    raise ValueError(f"plane must be one of xy, xz, yz, pca (got {plane})")


def fit_curve(pts, deg=3, n=400):
    """Polynomial of best fit through 2-D points, along their main direction. Returns (n, 2) curve points.

    The points are rotated so their main direction (largest spread) is horizontal, v = p(u) is fitted
    there, and the curve is rotated back - so arcs and steep sections fit as well as flat ones."""
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    uv = (pts - mean) @ vt.T                      # u along the main direction, v across it
    coeffs = np.polyfit(uv[:, 0], uv[:, 1], deg)
    u = np.linspace(*np.percentile(uv[:, 0], [1, 99]), n)   # percentiles: a stray point won't stretch it
    return np.column_stack([u, np.polyval(coeffs, u)]) @ vt + mean


def fit_circle(pts):
    """Least-squares circle through 2-D points. Returns (cx, cy, r, rms) with rms the RMS distance of
    the points from the circle."""
    x, y = pts[:, 0], pts[:, 1]
    # algebraic fit: x^2 + y^2 + D x + E y + F = 0 is linear in D, E, F
    A = np.column_stack([x, y, np.ones_like(x)])
    D, E, F = np.linalg.lstsq(A, -(x ** 2 + y ** 2), rcond=None)[0]
    c0 = np.array([-D / 2, -E / 2])
    r0 = np.sqrt(max(c0 @ c0 - F, 1e-12))

    # geometric refinement: minimise each point's distance to the circle
    def resid(p):
        return np.hypot(x - p[0], y - p[1]) - p[2]

    sol = least_squares(resid, [c0[0], c0[1], r0])
    cx, cy, r = sol.x
    rms = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
    return float(cx), float(cy), float(abs(r)), rms


def fit_ellipse(pts):
    """Least-squares ellipse through 2-D points (direct fit of Fitzgibbon et al., in the numerically stable
    form of Halir & Flusser): the conic a x^2 + b xy + c y^2 + d x + e y + f = 0 closest to the points
    algebraically, constrained to be an ellipse (4ac - b^2 > 0), so it stays an ellipse even for a short arc.
    Returns (cx, cy, a, b, angle_deg, rms): centre, semi-major and semi-minor axes, angle of the major axis
    from the horizontal axis, and the RMS distance of the points from the ellipse."""
    m, s = pts.mean(axis=0), pts.std()            # normalise for numerical stability
    x, y = ((pts - m) / s).T
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])   # premultiply by the inverse of the constraint matrix
    _, vecs = np.linalg.eig(M)
    vecs = np.real(vecs)
    cond = 4 * vecs[0] * vecs[2] - vecs[1] ** 2
    if not np.any(cond > 0):
        raise ValueError("No ellipse fits these points")
    a1 = vecs[:, np.argmax(cond > 0)]
    A, B, C, Dc, E, F = np.concatenate([a1, T @ a1])

    # conic -> centre, axes, angle (in normalised units)
    centre = np.linalg.solve([[2 * A, B], [B, 2 * C]], [-Dc, -E])
    fc = A * centre[0] ** 2 + B * centre[0] * centre[1] + C * centre[1] ** 2 + Dc * centre[0] + E * centre[1] + F
    lam, vec = np.linalg.eigh([[A, B / 2], [B / 2, C]])
    axes = np.sqrt(-fc / lam)                       # semi-axis along each eigenvector
    k = int(np.argmax(axes))                        # major axis
    phi = np.arctan2(vec[1, k], vec[0, k])
    cx, cy = centre * s + m
    a, b = axes[k] * s, axes[1 - k] * s

    # geometric refinement: the direct fit shrinks the ellipse when the points cover only part of it, so
    # minimise each point's (Sampson-approximated) distance to the ellipse, starting from the direct fit
    px, py = pts.T

    def resid(p):
        ex, ey, ea, eb, eph = p
        c, sn = np.cos(eph), np.sin(eph)
        u = (px - ex) * c + (py - ey) * sn          # point in the ellipse's own axes
        v = -(px - ex) * sn + (py - ey) * c
        q = u * u / ea ** 2 + v * v / eb ** 2 - 1
        grad = 2 * np.sqrt(u * u / ea ** 4 + v * v / eb ** 4) + 1e-12
        return q / grad

    sol = least_squares(resid, [cx, cy, a, b, phi], x_scale=[a, a, a, a, 1.0])
    cx, cy, a, b, phi = sol.x
    a, b = abs(a), abs(b)
    if b > a:                                       # keep a as the semi-major axis
        a, b, phi = b, a, phi + np.pi / 2
    angle = (np.degrees(phi) + 90) % 180 - 90       # an axis: report it in [-90, 90)

    # RMS distance: nearest point on a densely sampled ellipse
    from scipy.spatial import cKDTree
    dist, _ = cKDTree(ellipse_points(cx, cy, a, b, angle, 4000)).query(pts)
    return float(cx), float(cy), float(a), float(b), float(angle), float(np.sqrt(np.mean(dist ** 2)))


def ellipse_points(cx, cy, a, b, angle_deg, n=400):
    """(n, 2) points around an ellipse."""
    t = np.linspace(0, 2 * np.pi, n)
    ph = np.radians(angle_deg)
    u, v = a * np.cos(t), b * np.sin(t)
    return np.column_stack([cx + u * np.cos(ph) - v * np.sin(ph), cy + u * np.sin(ph) + v * np.cos(ph)])


def plot_fit(pts, curve, circle, labels=("x", "y"), title="point cloud", ellipse=None):
    """Plot the 2-D points, the fitted curve and circle (radius drawn and labelled) and, if given, the
    fitted ellipse (semi-axes drawn)."""
    cx, cy, r, rms = circle
    th = np.linspace(0, 2 * np.pi, 400)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(pts[:, 0], pts[:, 1], s=4, c="0.4", label=f"points ({len(pts)})")
    ax.plot(curve[:, 0], curve[:, 1], "-", color="tab:orange", lw=2, label="curve of best fit")
    ax.plot(cx + r * np.cos(th), cy + r * np.sin(th), "--", color="tab:blue", lw=1.5, label="circle of best fit")
    ax.plot(cx, cy, "+", color="tab:blue", ms=12, mew=2)

    # radius line: from the centre towards the middle of the points
    mid = pts.mean(axis=0) - [cx, cy]
    ang = np.arctan2(mid[1], mid[0])
    ex, ey = cx + r * np.cos(ang), cy + r * np.sin(ang)
    ax.plot([cx, ex], [cy, ey], "-", color="tab:red", lw=1.5)
    ax.annotate(f"r = {r:.4f}", ((cx + ex) / 2, (cy + ey) / 2), color="tab:red", fontsize=12,
                fontweight="bold", xytext=(6, 6), textcoords="offset points",
                bbox=dict(boxstyle="round", fc="white", ec="tab:red"))

    heading = f"{title}\ncircle: centre ({cx:.4f}, {cy:.4f}), radius {r:.4f}, RMS error {rms:.4f}"
    if ellipse is not None:
        ex0, ey0, ea, eb, eang, erms = ellipse
        ep = ellipse_points(ex0, ey0, ea, eb, eang)
        ax.plot(ep[:, 0], ep[:, 1], "-.", color="tab:green", lw=1.5, label="ellipse of best fit")
        ax.plot(ex0, ey0, "x", color="tab:green", ms=10, mew=2)
        ph = np.radians(eang)
        for length, d, name in ((ea, ph, "a"), (eb, ph + np.pi / 2, "b")):   # semi-major, semi-minor
            tx, ty = ex0 + length * np.cos(d), ey0 + length * np.sin(d)
            ax.plot([ex0, tx], [ey0, ty], "-", color="tab:green", lw=1.2)
            ax.annotate(f"{name} = {length:.4f}", (tx, ty), color="tab:green", fontsize=10, fontweight="bold",
                        xytext=(4, 4), textcoords="offset points",
                        bbox=dict(boxstyle="round", fc="white", ec="tab:green"))
        heading += (f"\nellipse: centre ({ex0:.4f}, {ey0:.4f}), semi-axes a = {ea:.4f}, b = {eb:.4f}, "
                    f"angle {eang:.1f} deg, RMS error {erms:.4f}")

    ax.set_aspect("equal")
    ax.set(xlabel=labels[0], ylabel=labels[1])
    ax.set_title(heading)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    plt.tight_layout()
    plt.show()


def analyse_pcd(path, box=None, plane="xy", deg=3, show=True):
    """Load a .pcd, optionally crop to box=((x0, x1), (y0, y1), (z0, z1)), project to 2-D, fit the curve
    and circle, print the radius and (if show) plot everything. Returns (cx, cy, r, rms)."""
    pcd = load_pcd(path)
    if box is not None:
        pcd = crop_pcd(pcd, *box)
    pts3 = np.asarray(pcd.points)
    if len(pts3) < 3:
        raise ValueError("Need at least 3 points to fit a circle")
    pts, labels = project_2d(pts3, plane)
    curve = fit_curve(pts, deg)
    circle = fit_circle(pts)
    cx, cy, r, rms = circle
    print(f"circle in {plane} plane: centre ({cx:.4f}, {cy:.4f}), radius {r:.4f}, "
          f"diameter {2 * r:.4f}, RMS error {rms:.4f}  (cloud units)")
    try:
        ellipse = fit_ellipse(pts)
        ex0, ey0, ea, eb, eang, erms = ellipse
        print(f"ellipse in {plane} plane: centre ({ex0:.4f}, {ey0:.4f}), semi-axes a = {ea:.4f}, b = {eb:.4f}, "
              f"angle {eang:.1f} deg, RMS error {erms:.4f}  (cloud units)")
    except (ValueError, np.linalg.LinAlgError) as err:
        ellipse = None
        print(f"ellipse fit failed: {err}")
    if show:
        plot_fit(pts, curve, circle, labels, title=f"{path}  ({plane} plane)", ellipse=ellipse)
    return circle


def main(argv):
    opts = dict(a.lower().split("=", 1) for a in argv if "=" in a)
    rest = [a for a in argv if "=" not in a]
    nums = [float(a) for a in rest if re.fullmatch(r"-?\d+(\.\d*)?|-?\.\d+", a)]
    files = [a for a in rest if not re.fullmatch(r"-?\d+(\.\d*)?|-?\.\d+", a)]
    if len(files) != 1 or len(nums) not in (0, 6):
        sys.exit(__doc__)
    box = (nums[0:2], nums[2:4], nums[4:6]) if nums else None
    analyse_pcd(files[0], box, plane=opts.get("plane", "xy"), deg=int(opts.get("deg", 3)))


if __name__ == "__main__":
    main(sys.argv[1:])
