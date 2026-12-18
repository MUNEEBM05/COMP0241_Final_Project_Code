"""Stereo depth, one step at a time, saving a picture after each step.

    python t_2_c_height_stereo.py LEFT_DIR RIGHT_DIR [calib=CALIB.npz] [pair=NAME] [min=5000]
                                  [x0=.. x1=.. y0=.. y1=.. [n=10] [out=FILE.csv]] [nogui]

LEFT_DIR and RIGHT_DIR are folders of images; a pair is one file name found in both. Without pair= every
pair is processed in turn (natural order: pair_2 before pair_10) and a summary of the box results is printed
at the end. With pair= only that one pair is run: give the file name (pair_05 or pair_05.jpg) or its number (5).
With out= (needs the box) the minimum Z and the mean of the n lowest Z of each pair are written to a CSV file,
one row per pair as it finishes.

Steps (each a function, each saves a figure into ./stereo_steps/):
    1. intrinsics  - undistort each camera on its own with K and D            -> 1_intrinsics.png
    2. extrinsics  - rotate both cameras into a common, row-aligned frame      -> 2_rectified.png
                     (R1/R2/P1/P2 from R and T), shown with epipolar lines
    3. matching    - for one pixel, slide along the same row in the right     -> 3_matching.png
                     image and score every shift (sum of absolute differences)
    4. disparity   - do that for every pixel (OpenCV SGBM)                     -> 4_disparity.png
    5. depth       - Z = f * B / d                                             -> 5_depth.png
    6. GUI         - both rectified images with pixel axes; pick a row (type it or click) to plot the
                     red - blue value (R - B) along it in each image.
    7. GUI         - click two pixels A, B in the left image: each becomes a 3-D point
                     (Z = f*B/d, X = (x-cx)*Z/f, Y = (y-cy)*Z/f) and |AB| is shown in mm.
                     With x0= x1= y0= y1= (pixels of the rectified left image) a box is drawn in yellow
                     and the minimum Z of all matched pixels inside it (Z = f*B/d) is printed and shown,
                     with the mean of the n lowest Zs in the box (n= , default 10).
                     Add "nogui" to skip steps 6 and 7 (the box minimum is still printed).

The calibration .npz is the one written by stereo_calibration.py (keys K1 D1 K2 D2 R T R1 R2 P1 P2 Q image_size).
Give it with calib=FILE (a bare FILE.npz argument also works). If none is given, stereo_calibration.npz in the
folder that holds LEFT_DIR is used.
"""
import os
import re
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_steps")


# --------------------------------------------------------------------------------------------- helpers
def save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def draw_rows(img, step=40, colour=(0, 255, 0)):
    """Horizontal lines every `step` px: after rectification a feature sits on the same line in both images."""
    out = img.copy()
    for y in range(0, out.shape[0], step):
        cv2.line(out, (0, y), (out.shape[1], y), colour, 1)
    return out

# what each key in the .npz means, in the order it is printed
CALIB_NOTES = {
    "K1": "left camera matrix (intrinsics): [[fx, 0, cx], [0, fy, cy], [0, 0, 1]], px",
    "D1": "left distortion coefficients [k1, k2, p1, p2, k3]",
    "K2": "right camera matrix (intrinsics), px",
    "D2": "right distortion coefficients [k1, k2, p1, p2, k3]",
    "R": "rotation of the right camera relative to the left (extrinsics)",
    "T": "translation of the right camera relative to the left, mm (|T| = baseline B)",
    "E": "essential matrix: x_r^T E x_l = 0 for normalised image points",
    "F": "fundamental matrix: x_r^T F x_l = 0 for pixel points (epipolar constraint)",
    "R1": "rectifying rotation for the left camera",
    "R2": "rectifying rotation for the right camera",
    "P1": "rectified left projection: [[f, 0, cx, 0], [0, f, cy, 0], [0, 0, 1, 0]]",
    "P2": "rectified right projection: same as P1 but P2[0,3] = -f*B",
    "Q": "disparity-to-depth matrix: [x, y, d, 1] -> [X, Y, Z, W], Z/W = f*B/d",
    "image_size": "(width, height) the calibration was made for, px",
    "rms": "RMS reprojection error of the stereo calibration, px (below ~1 is good)",
    "roi_left": "valid region of the rectified left image (x, y, w, h)",
    "roi_right": "valid region of the rectified right image (x, y, w, h)",
    "camera_left": "camera index used as the left camera when capturing",
    "camera_right": "camera index used as the right camera when capturing",
    "board": "calibration target used",
}
# --------------------------------------------------------------------------------------------- step 0
def load_calibration(path):
    """Load the stereo calibration and print what it says about the rig."""
    d = np.load(path)
    calib = {k: d[k] for k in d.files}
    calib["image_size"] = tuple(int(v) for v in calib["image_size"])
    calib["baseline"] = float(np.linalg.norm(calib["T"]))   # mm, distance between the two camera centres
    calib["f"] = float(calib["P1"][0, 0])                      # px, focal length after rectification
    report = calibration_report(calib, path)
    #print(report)
    # os.makedirs(OUT_DIR, exist_ok=True)
    # txt = os.path.join(OUT_DIR, "0_calibration.txt")
    # with open(txt, "w", encoding="utf-8") as fh:
    #     fh.write(report + "\n")
    # print(f"  saved {txt}")
    return calib





def calibration_report(calib, path):
    """Every value in the calibration file, with what it means, followed by the numbers depth needs."""
    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    lines = [f"Calibration file: {path}", "=" * 100]
    keys = [k for k in CALIB_NOTES if k in calib] + \
           [k for k in calib if k not in CALIB_NOTES and k not in ("baseline", "f")]
    for k in keys:
        v = np.asarray(calib[k])
        lines.append(f"{k}  -  {CALIB_NOTES.get(k, '')}")
        if k == "F":   # its entries are tiny: fixed-point would show them as 0
            text = np.array2string(v, formatter={"float_kind": lambda x: f"{x: .4e}"})
        else:
            text = str(v.item() if v.ndim == 0 else v)
        lines.append("    " + text.replace("\n", "\n    "))
        lines.append("")

    K1, K2, P1, P2, T = calib["K1"], calib["K2"], calib["P1"], calib["P2"], calib["T"].ravel()
    angle = np.degrees(np.linalg.norm(cv2.Rodrigues(calib["R"])[0]))
    lines += ["Derived values", "=" * 100,
              f"left  intrinsics:  fx = {K1[0,0]:.2f} px, fy = {K1[1,1]:.2f} px, cx = {K1[0,2]:.2f}, cy = {K1[1,2]:.2f}",
              f"right intrinsics:  fx = {K2[0,0]:.2f} px, fy = {K2[1,1]:.2f} px, cx = {K2[0,2]:.2f}, cy = {K2[1,2]:.2f}",
              f"rectified focal length f = P1[0,0] = {P1[0,0]:.2f} px  (use this in Z = f*B/d)",
              f"rectified principal point (cx, cy) = ({P1[0,2]:.2f}, {P1[1,2]:.2f}) px",
              f"baseline B = |T| = {np.linalg.norm(T):.2f} mm  (T = [{T[0]:.2f}, {T[1]:.2f}, {T[2]:.2f}] mm)",
              f"check: -P2[0,3] / P2[0,0] = {-P2[0,3] / P2[0,0]:.2f} mm  (should equal B)",
              f"rotation between the cameras = {angle:.3f} deg",
              f"f * B = {P1[0,0] * np.linalg.norm(T):.0f} px*mm  ->  Z (mm) = {P1[0,0] * np.linalg.norm(T):.0f} / d (px)"]
    return "\n".join(lines)


# Step 1 --------------------------------------------------------------------------------------------- 
def undistort_intrinsics(left, right, calib):
    """Step 1 - intrinsics only. Each camera is corrected on its own: lens distortion (D) removed using K.
    The two images are NOT yet aligned with each other."""
    und_l = cv2.undistort(left, calib["K1"], calib["D1"])
    und_r = cv2.undistort(right, calib["K2"], calib["D2"])

    # how far each pixel moved: shows where the lens bends the image most (usually the corners)
    def shift_map(K, D):
        h, w = left.shape[:2]
        mx, my = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
        gx, gy = np.meshgrid(np.arange(w), np.arange(h))
        return np.hypot(mx - gx, my - gy)

    fig, ax = plt.subplots(2, 3, figsize=(16, 7))
    for row, (name, raw, und, K, D) in enumerate([("left", left, und_l, calib["K1"], calib["D1"]),
                                                  ("right", right, und_r, calib["K2"], calib["D2"])]):
        ax[row, 0].imshow(rgb(raw)); ax[row, 0].set_title(f"{name}: raw")
        ax[row, 1].imshow(rgb(und)); ax[row, 1].set_title(f"{name}: undistorted (K, D)")
        im = ax[row, 2].imshow(shift_map(K, D), cmap="magma")
        ax[row, 2].set_title(f"{name}: pixel shift from distortion (px)")
        fig.colorbar(im, ax=ax[row, 2], fraction=0.03)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Step 1 - intrinsics: each camera corrected on its own")
    #save(fig, "1_intrinsics.png")
    return und_l, und_r


# Step 2 ---------------------------------------------------------------------------------------------
def rectify_extrinsics(left, right, calib):
    """Step 2 - extrinsics. R and T (right camera relative to left) give rotations R1, R2 that turn both cameras
    to face the same way, and new projections P1, P2 with the same f and cy. After this, a point in the scene lies
    on the SAME ROW in both images, so matching becomes a 1-D search along the row."""
    size = calib["image_size"]
    maps = [cv2.initUndistortRectifyMap(calib[f"K{i}"], calib[f"D{i}"], calib[f"R{i}"], calib[f"P{i}"], size,
                                        cv2.CV_16SC2) for i in (1, 2)]
    rect_l = cv2.remap(left, *maps[0], cv2.INTER_LINEAR)
    rect_r = cv2.remap(right, *maps[1], cv2.INTER_LINEAR)

    fig, ax = plt.subplots(2, 1, figsize=(14, 10))
    ax[0].imshow(rgb(draw_rows(np.hstack([left, right]), colour=(0, 0, 255))))
    ax[0].set_title("before: raw pair - the same feature is on different rows")
    ax[1].imshow(rgb(draw_rows(np.hstack([rect_l, rect_r]))))
    ax[1].set_title("after: rectified pair (R1/P1, R2/P2) - each feature on the same row in both images")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"Step 2 - extrinsics: baseline {calib['baseline']:.0f} mm, "
                 f"rotation between cameras {np.degrees(np.linalg.norm(cv2.Rodrigues(calib['R'])[0])):.2f} deg")
    #save(fig, "2_rectified.png")
    return rect_l, rect_r


# Step 3 ---------------------------------------------------------------------------------------------
# No longer required - Used for inititial fact finding   
def match_one_pixel(rect_l, rect_r, x, y, max_disp, block=11):
    """Step 3 - matching, by hand, for one pixel. Take a block around (x, y) in the left image and slide it LEFT
    along the same row of the right image; score each shift d by the sum of absolute differences (SAD).
    The best d (lowest cost) is the disparity of that pixel."""
    gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r = block // 2
    patch = gl[y - r:y + r + 1, x - r:x + r + 1]
    ds = np.arange(0, min(max_disp, x - r) + 1)
    costs = np.array([np.abs(patch - gr[y - r:y + r + 1, x - d - r:x - d + r + 1]).sum() for d in ds])
    best = int(ds[np.argmin(costs)])

    # difference image of the whole pair at the best shift: where it is dark, that shift explains the scene
    shifted_r = np.roll(gr, best, axis=1)
    diff0 = np.abs(gl - gr)
    diffb = np.abs(gl - shifted_r)

    fig = plt.figure(figsize=(16, 10))
    a1 = fig.add_subplot(2, 2, 1); a1.imshow(rgb(rect_l)); a1.set_title(f"left: block at ({x}, {y})")
    a1.add_patch(plt.Rectangle((x - r, y - r), block, block, fill=False, ec="lime", lw=2))
    a2 = fig.add_subplot(2, 2, 2); a2.imshow(rgb(rect_r)); a2.set_title(f"right: search along row {y}, best d = {best} px")
    a2.axhline(y, color="yellow", lw=0.8)
    a2.add_patch(plt.Rectangle((x - best - r, y - r), block, block, fill=False, ec="red", lw=2))
    a3 = fig.add_subplot(2, 2, 3); a3.plot(ds, costs); a3.axvline(best, color="red", ls="--")
    a3.set_xlabel("disparity d (px)"); a3.set_ylabel("SAD cost"); a3.set_title("matching cost along the row")
    a4 = fig.add_subplot(2, 2, 4)
    a4.imshow(np.hstack([diff0, diffb]), cmap="gray", vmax=80)
    a4.set_title(f"|left - right| : unshifted (left half) vs right shifted by {best} px (right half)")
    for a in (a1, a2, a4):
        a.axis("off")
    fig.suptitle("Step 3 - matching one pixel by sliding a block along the row")
    #save(fig, "3_matching.png")
    return best


# Step 4 ---------------------------------------------------------------------------------------------
def compute_disparity(rect_l, rect_r, num_disp, block=5):
    """Step 4 - the same idea for every pixel. SGBM also adds smoothness penalties (P1, P2) so neighbouring
    pixels prefer similar disparities. Returns disparity in px (<= 0 where no match)."""
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disp, blockSize=block,
                                    P1=8 * block ** 2, P2=32 * block ** 2, uniquenessRatio=10,
                                    speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
    disp = matcher.compute(gl, gr).astype(np.float32) / 16.0   # SGBM returns 16 * disparity

    shown = np.where(disp > 0, disp, np.nan)
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ax[0].imshow(rgb(rect_l)); ax[0].set_title("rectified left")
    ax[0].axvline(num_disp, color="red", ls="--", lw=1)
    im = ax[1].imshow(shown, cmap="turbo"); fig.colorbar(im, ax=ax[1], fraction=0.03, label="disparity (px)")
    ax[1].axvline(num_disp, color="red", ls="--", lw=1)
    ax[1].set_title(f"disparity (0-{num_disp} px searched; left of red line can't be matched)")
    for a in ax:
        a.axis("off")
    fig.suptitle(f"Step 4 - disparity for every pixel: {100 * np.mean(disp > 0):.0f}% matched")
    #save(fig, "4_disparity.png")
    return disp


# Step 5 ---------------------------------------------------------------------------------------------
def disparity_to_depth(disp, calib, rect_l, point=None):
    """Step 5 - triangulate. Similar triangles: Z = f * B / d (mm). A larger disparity means a closer point."""
    Z = np.full(disp.shape, np.nan, np.float32)
    ok = disp > 0
    Z[ok] = calib["f"] * calib["baseline"] / disp[ok]

    fig, ax = plt.subplots(1, 2, figsize=(16, 5))
    ax[0].imshow(rgb(rect_l)); ax[0].set_title("rectified left")
    zm = Z / 1000
    im = ax[1].imshow(zm, cmap="turbo_r", vmin=np.nanpercentile(zm, 5), vmax=np.nanpercentile(zm, 95))
    fig.colorbar(im, ax=ax[1], fraction=0.03, label="Z (m)")
    title = f"depth Z = f*B/d  (median {np.nanmedian(zm):.2f} m)"
    if point is not None:
        x, y = point
        win = Z[y - 5:y + 6, x - 5:x + 6]
        z = np.nanmedian(win) / 1000 if np.any(~np.isnan(win)) else float("nan")
        for a in ax:
            a.plot(x, y, "w+", ms=14, mew=2)
        title += f"; at ({x}, {y}): {z:.2f} m"
        print(f"  depth at ({x}, {y}): {z:.2f} m")
    ax[1].set_title(title)
    for a in ax:
        a.axis("off")
    fig.suptitle("Step 5 - depth from disparity")
    #save(fig, "5_depth.png")
    return Z


# Step 7 ---------------------------------------------------------------------------------------------
def row_intensity_gui(rect_l, rect_r, calib, start_row=None):
    """Step 7 - interactive. Both rectified images with pixel axes; type a row (or click on either image) to plot
    the red - blue value (R - B) along that row in each image. After rectification the two profiles should look alike,
    the right one shifted LEFT by the disparity. Two points, P1 and P2: for each, set the same feature in both
    plots (type x left / x right, or left-click = P1, right-click = P2): d = x_left - x_right, and the depth
    Z = f * B / d is worked out below the plots with the calibration's f and B (and Z(P2) - Z(P1))."""
    from matplotlib.widgets import TextBox
    plt.switch_backend("TkAgg")

    # value plotted along the row: red minus blue (OpenCV images are BGR, so channel 2 - channel 0),
    # as signed ints so negative values (bluer than red) are kept: range -255 .. 255
    def red_minus_blue(img):
        return img[:, :, 2].astype(np.int16) - img[:, :, 0].astype(np.int16)

    gl = red_minus_blue(rect_l)
    gr = red_minus_blue(rect_r)
    h, w = gl.shape
    row = h // 2 if start_row is None else int(np.clip(start_row, 0, h - 1))

    fig = plt.figure(figsize=(15, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1], hspace=0.3, bottom=0.2)
    ax_l, ax_r = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_pl = fig.add_subplot(gs[1, 0])
    ax_pr = fig.add_subplot(gs[1, 1], sharex=ax_pl, sharey=ax_pl)

    ax_l.imshow(rgb(rect_l)); ax_l.set_title("rectified left")
    ax_r.imshow(rgb(rect_r)); ax_r.set_title("rectified right")
    for a in (ax_l, ax_r):
        a.set_xlabel("x (px)"); a.set_ylabel("y (px)")
    lines = [a.axhline(row, color="yellow", lw=1) for a in (ax_l, ax_r)]

    xs = np.arange(w)
    (prof_l,) = ax_pl.plot(xs, gl[row], color="tab:blue", lw=0.8)
    (prof_r,) = ax_pr.plot(xs, gr[row], color="tab:red", lw=0.8)
    for a in (ax_pl, ax_pr):
        a.set_xlim(0, w - 1); a.set_ylim(-255, 255)
        a.axhline(0, color="0.5", lw=0.6)
        a.set_xlabel("x (px)"); a.set_ylabel("red - blue value")
        a.grid(alpha=0.3)

    box = TextBox(fig.add_axes([0.12, 0.13, 0.08, 0.04]), f"row (0-{h - 1}): ", initial=str(row))
    # P1 boxes (left column) and P2 boxes (right column)
    box_xl = TextBox(fig.add_axes([0.12, 0.08, 0.08, 0.04]), f"P1 x left (0-{w - 1}): ", initial="")
    box_xr = TextBox(fig.add_axes([0.12, 0.03, 0.08, 0.04]), f"P1 x right (0-{w - 1}): ", initial="")
    box_xl2 = TextBox(fig.add_axes([0.32, 0.08, 0.08, 0.04]), f"P2 x left (0-{w - 1}): ", initial="")
    box_xr2 = TextBox(fig.add_axes([0.32, 0.03, 0.08, 0.04]), f"P2 x right (0-{w - 1}): ", initial="")

    # one cursor per point (P1, P2) per intensity plot: a vertical line, a dot on the curve, a readout,
    # and a marker on its image.  P1 = black / cyan, P2 = magenta
    POINT_STYLE = {"P1": dict(line="k", mark="cyan", sym="+", tx=0.01, ha="left"),
                   "P2": dict(line="magenta", mark="magenta", sym="x", tx=0.99, ha="right")}
    cursors = {}
    for pt, s in POINT_STYLE.items():
        for plot_ax, img_ax, gray, colour in ((ax_pl, ax_l, gl, "tab:blue"), (ax_pr, ax_r, gr, "tab:red")):
            cursors[(pt, plot_ax)] = dict(
                gray=gray, x=None, pt=pt,
                vline=plot_ax.axvline(0, color=s["line"], lw=0.8, ls="--", visible=False),
                dot=plot_ax.plot([], [], "o", color=colour, mec=s["line"], ms=6)[0],
                text=plot_ax.text(s["tx"], 0.97, "", transform=plot_ax.transAxes, va="top", ha=s["ha"],
                                  fontsize=10, color=s["line"],
                                  bbox=dict(boxstyle="round", fc="white", ec="0.6")),
                mark=img_ax.plot([], [], s["sym"], color=s["mark"], ms=14, mew=2)[0])
    state = {"row": row}

    # for each point: Z = f * B / d from its two cursors' x coordinates, then the real 3-D point in the
    # rectified left camera frame (mm):  X = (x_left - cx) * Z / f,  Y = (row - cy) * Z / f
    f, B = calib["f"], calib["baseline"]
    cx, cy = float(calib["P1"][0, 2]), float(calib["P1"][1, 2])
    depth_text = fig.text(0.47, 0.005, "", fontsize=9, family="monospace", va="bottom",
                          bbox=dict(boxstyle="round", fc="#fff8e0", ec="0.6"))

    def point_3d(pt):
        """(text lines, [X, Y, Z] in mm or None) for one point."""
        xl, xr = cursors[(pt, ax_pl)]["x"], cursors[(pt, ax_pr)]["x"]
        if xl is None or xr is None:
            return [f"{pt}: set x left and x right (type, or {'left' if pt == 'P1' else 'right'}-click the plots)"], None
        d = xl - xr
        if d <= 0:
            return [f"{pt}: d = {xl} - {xr} = {d} px -> must be > 0 (the right x should be smaller)"], None
        r = state["row"]
        Z = f * B / d
        P = np.array([(xl - cx) * Z / f, (r - cy) * Z / f, Z])
        return [f"{pt}: ({xl}, {r}) px   d = {xl} - {xr} = {d} px   Z = f*B/d = {Z:.0f} mm",
                f"    X = {P[0]:8.1f}   Y = {P[1]:8.1f}   Z = {P[2]:8.1f} mm"], P

    def update_depth():
        out = [f"f = {f:.2f} px   B = |T| = {B:.2f} mm   (cx, cy) = ({cx:.1f}, {cy:.1f}) px   "
               f"(left camera frame)"]
        P = {}
        for pt in POINT_STYLE:
            lines_pt, P[pt] = point_3d(pt)
            out += lines_pt
        if P["P1"] is not None and P["P2"] is not None:
            dX, dY, dZ = P["P2"] - P["P1"]
            dist = float(np.linalg.norm(P["P2"] - P["P1"]))
            out.append(f"|P1P2| = sqrt({dX:.1f}^2 + {dY:.1f}^2 + {dZ:.1f}^2) = {dist:.1f} mm = {dist / 1000:.3f} m")
        depth_text.set_text("\n".join(out))

    def draw_cursor(c):
        if c["x"] is None:
            return
        x, r = c["x"], state["row"]
        v = int(c["gray"][r, x])
        c["vline"].set_xdata([x, x]); c["vline"].set_visible(True)
        c["dot"].set_data([x], [v])
        c["mark"].set_data([x], [r])
        c["text"].set_text(f"{c['pt']}: x = {x} px\nR - B = {v}")

    def set_row(r):
        r = int(np.clip(r, 0, h - 1))
        state["row"] = r
        for ln in lines:
            ln.set_ydata([r, r])
        prof_l.set_ydata(gl[r]); prof_r.set_ydata(gr[r])
        ax_pl.set_title(f"left, row {r}"); ax_pr.set_title(f"right, row {r}")
        for c in cursors.values():
            draw_cursor(c)   # same x, new row: update the value
        update_depth()
        if box.text != str(r):
            box.set_val(str(r))   # keeps the box in step with clicks (calls submit again, harmlessly)
        fig.canvas.draw_idle()

    def on_submit(text):
        try:
            set_row(int(float(text)))
        except ValueError:
            pass

    x_boxes = {("P1", ax_pl): box_xl, ("P1", ax_pr): box_xr,
               ("P2", ax_pl): box_xl2, ("P2", ax_pr): box_xr2}

    def set_cursor(key, x):
        c = cursors[key]
        c["x"] = int(np.clip(round(x), 0, w - 1))
        draw_cursor(c)
        update_depth()
        if x_boxes[key].text != str(c["x"]):
            x_boxes[key].set_val(str(c["x"]))   # keeps the box in step with clicks
        fig.canvas.draw_idle()

    def on_submit_x(key):
        def handler(text):
            try:
                set_cursor(key, float(text))
            except ValueError:
                pass
        return handler

    def on_click(event):
        if event.xdata is None or event.ydata is None or getattr(fig.canvas.toolbar, "mode", "") != "":
            return
        if event.inaxes in (ax_l, ax_r):
            set_row(round(event.ydata))
        elif event.inaxes in (ax_pl, ax_pr):
            pt = "P2" if event.button == 3 else "P1"   # left-click = P1, right-click = P2
            set_cursor((pt, event.inaxes), event.xdata)

    box.on_submit(on_submit)
    for key, tb in x_boxes.items():
        tb.on_submit(on_submit_x(key))
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.suptitle("Step 7 - red - blue (R - B) along one row (type a row and press Enter, or click an image; "
                 "type an x, or left-click (P1) / right-click (P2) a plot)")
    set_row(row)
    fig._keep = (box, *x_boxes.values())   # keep the widgets alive while the window is open
    plt.show()


# --------------------------------------------------------------------------------------------- step 7
def box_min_z(disp, calib, box, n=10):
    """Minimum depth Z (mm) over every pixel in the box (x0, x1, y0, y1) of the rectified left image.
    Each pixel with a match (d > 0) gives Z = f * B / d, so the minimum Z is the pixel with the largest
    disparity. Also averages the n lowest Zs in the box (fewer if the box has fewer matched pixels).
    Returns (Z_min, (x, y), [X, Y, Z], Z_mean_n, n_used) or None if no pixel in the box has a match."""
    f, B = calib["f"], calib["baseline"]
    cx, cy = float(calib["P1"][0, 2]), float(calib["P1"][1, 2])
    x0, x1, y0, y1 = box
    patch = disp[y0:y1 + 1, x0:x1 + 1]
    valid = patch > 0
    n_all, n_ok = patch.size, int(valid.sum())
    print(f"  box x {x0}-{x1}, y {y0}-{y1} px: {n_ok} of {n_all} pixels have a disparity")
    if n_ok == 0:
        print("  no matched pixels in the box -> no minimum Z")
        return None
    iy, ix = np.unravel_index(np.argmax(np.where(valid, patch, -np.inf)), patch.shape)
    x, y = x0 + int(ix), y0 + int(iy)
    d = float(patch[iy, ix])
    Z = f * B / d
    P = np.array([(x - cx) * Z / f, (y - cy) * Z / f, Z])
    print(f"  minimum Z in box = {Z:.1f} mm = {Z / 1000:.3f} m  at ({x}, {y}) px, d = {d:.2f} px  "
          f"(X = {P[0]:.1f}, Y = {P[1]:.1f} mm)")

    # the n lowest Zs = the n largest disparities among the matched pixels
    Zs = np.sort(f * B / patch[valid].astype(np.float64))
    n_used = min(int(n), Zs.size)
    low = Zs[:n_used]
    Z_mean = float(low.mean())
    print(f"  mean of the {n_used} lowest Z in box = {Z_mean:.1f} mm = {Z_mean / 1000:.3f} m  "
          f"(range {low[0]:.1f} - {low[-1]:.1f} mm, std {low.std():.1f} mm)")
    if n_used < n:
        print(f"  (only {n_used} matched pixels in the box, fewer than n = {n})")
    return Z, (x, y), P, Z_mean, n_used


def point_distance_gui(rect_l, disp, calib, win=7, box=None, box_result=None, title=""):
    """Step 7 - interactive. Click two pixels A and B on the rectified left image (or the disparity map). Each is
    turned into a 3-D point in the left camera's rectified frame (mm) by back-projecting through the pinhole:
        d = median SGBM disparity in a win x win window around the pixel (ignores unmatched pixels)
        Z = f * B / d,   X = (x - cx) * Z / f,   Y = (y - cy) * Z / f
    (the same result as cv2.reprojectImageTo3D with Q), and the straight-line distance |A - B| is shown.
    A third click starts a new pair; right-click clears."""
    plt.switch_backend("TkAgg")
    f, B = calib["f"], calib["baseline"]
    cx, cy = float(calib["P1"][0, 2]), float(calib["P1"][1, 2])
    h, w = disp.shape
    r = win // 2

    def point_3d(x, y):
        patch = disp[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1]
        good = patch[patch > 0]
        if good.size == 0:
            return None, None
        d = float(np.median(good))
        Z = f * B / d
        return d, np.array([(x - cx) * Z / f, (y - cy) * Z / f, Z])

    fig = plt.figure(figsize=(15, 8))
    gs = fig.add_gridspec(1, 2, bottom=0.25)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1], sharex=ax_img, sharey=ax_img)
    ax_img.imshow(rgb(rect_l)); ax_img.set_title("rectified left: showing scope box and lowest point")
    im = ax_d.imshow(np.where(disp > 0, disp, np.nan), cmap="turbo")
    fig.colorbar(im, ax=ax_d, fraction=0.03, label="disparity (px)")
    ax_d.set_title("disparity: showing scope box and lowest point")
    for a in (ax_img, ax_d):
        a.set_xlabel("x (px)"); a.set_ylabel("y (px)")

    # the x-y box from the command line, with the pixel of minimum Z marked
    box_line = None
    if box is not None:
        x0, x1, y0, y1 = box
        for a in (ax_img, ax_d):
            a.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1,
                                      fill=False, ec="yellow", lw=2))
            if box_result is not None:
                a.plot(*box_result[1], "x", color="yellow", ms=12, mew=2.5)
        if box_result is None:
            box_line = f"box x {x0}-{x1}, y {y0}-{y1} px: no matched pixels"
        else:
            Zb, (bx, by), _, Zm, nm = box_result
            box_line = (f"box x {x0}-{x1}, y {y0}-{y1} px: minimum Z = {Zb:.1f} mm = {Zb / 1000:.3f} m "
                        f"at ({bx}, {by}) px (yellow x);  mean of {nm} lowest Z = {Zm:.1f} mm")

    # per axis: the A-B line, the two dots and their labels
    marks = {}
    for a in (ax_img, ax_d):
        marks[a] = dict(line=a.plot([], [], "-", color="white", lw=1.5)[0],
                        dots=a.plot([], [], "o", color="magenta", mec="k", ms=7)[0],
                        labels=[a.text(0, 0, n, color="magenta", fontsize=12, fontweight="bold", visible=False,
                                       bbox=dict(boxstyle="round", fc="white", ec="none", alpha=0.7))
                                for n in "AB"])
    info = fig.text(0.04, 0.02, "", fontsize=10, family="monospace", va="bottom",
                    bbox=dict(boxstyle="round", fc="#fff8e0", ec="0.6"))
    pts = []

    def redraw():
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        for m in marks.values():
            m["line"].set_data(xs, ys)
            m["dots"].set_data(xs, ys)
            for i, lab in enumerate(m["labels"]):
                lab.set_visible(i < len(pts))
                if i < len(pts):
                    lab.set_position((xs[i] + 10, ys[i] - 10))

        lines = [f"f = P1[0,0] = {f:.2f} px   B = |T| = {B:.2f} mm   (cx, cy) = ({cx:.1f}, {cy:.1f}) px   "
                 f"window {win}x{win}"]
        if box_line:
            lines.append(box_line)
        P = []
        for name, (x, y) in zip("AB", pts):
            d, X = point_3d(x, y)
            P.append(X)
            if X is None:
                lines.append(f"{name}: ({x}, {y}) px  ->  no disparity within {win}x{win} - pick a textured point")
            else:
                lines.append(f"{name}: ({x}, {y}) px  d = {d:6.2f} px  ->  "
                             f"X = {X[0]:8.1f}  Y = {X[1]:8.1f}  Z = {X[2]:8.1f} mm")
        if len(pts) < 2:
            lines.append("click point " + "AB"[len(pts)] + " (right-click clears)")
        elif P[0] is not None and P[1] is not None:
            dX, dY, dZ = P[1] - P[0]
            dist = float(np.linalg.norm(P[1] - P[0]))
            px = float(np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]))
            lines.append(f"|AB| = sqrt({dX:.1f}^2 + {dY:.1f}^2 + {dZ:.1f}^2) = {dist:.1f} mm = {dist / 1000:.3f} m"
                         f"   (image distance {px:.1f} px)")
            print(f"  A {pts[0]} -> B {pts[1]}: {dist:.1f} mm")
        info.set_text("\n".join(lines))
        fig.canvas.draw_idle()

    def on_click(event):
        if event.inaxes not in marks or event.xdata is None or getattr(fig.canvas.toolbar, "mode", "") != "":
            return
        if event.button == 3:
            pts.clear()
        else:
            if len(pts) == 2:
                pts.clear()
            pts.append((int(np.clip(round(event.xdata), 0, w - 1)), int(np.clip(round(event.ydata), 0, h - 1))))
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.suptitle("Step 6 - Depth of lowest cloud point in box" + (f"  [{title}]" if title else ""))
    redraw()
    plt.show()


# --------------------------------------------------------------------------------------------- main
IMG_EXTS = (".jpg", ".jpeg", ".png")


def _natural_key(name):
    """Sort pair_2 before pair_10 (numbers compared as numbers)."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def find_pairs(left_dir, right_dir):
    """Image files with the same name in both folders, in natural order: [(name, left_path, right_path), ...]."""
    left_names = {f for f in os.listdir(left_dir) if f.lower().endswith(IMG_EXTS)}
    right_names = {f for f in os.listdir(right_dir) if f.lower().endswith(IMG_EXTS)}
    only_l, only_r = sorted(left_names - right_names), sorted(right_names - left_names)
    if only_l or only_r:
        print(f"  skipping {len(only_l)} left-only and {len(only_r)} right-only images (no partner)")
    return [(f, os.path.join(left_dir, f), os.path.join(right_dir, f))
            for f in sorted(left_names & right_names, key=_natural_key)]


def pick_pair(pairs, which):
    """One pair by file name (with or without extension, e.g. pair_05 or pair_05.jpg) or by number (e.g. 5 -> pair_05)."""
    for p in pairs:
        if which.lower() in (p[0].lower(), os.path.splitext(p[0])[0].lower()):
            return p
    if which.isdigit():   # match the number in the name, so 5 finds pair_05 or pair_5
        for p in pairs:
            nums = re.findall(r"\d+", os.path.splitext(p[0])[0])
            if nums and int(nums[-1]) == int(which):
                return p
    sys.exit(f"No pair called '{which}' in both folders.")


def main(argv):
    opts = dict(a.lower().split("=", 1) for a in argv if re.fullmatch(r"(min|x0|x1|y0|y1|n)=\d+(\.\d+)?", a.lower()))
    pair_arg = next((a.split("=", 1)[1] for a in argv if a.lower().startswith("pair=")), None)
    out_path = next((a.split("=", 1)[1] for a in argv if a.lower().startswith("out=")), None)
    dirs = [a for a in argv if os.path.isdir(a)]
    calib_arg = next((a.split("=", 1)[1] for a in argv if a.lower().startswith("calib=")), None)
    npz = [a for a in argv if a.lower().endswith(".npz") and not a.lower().startswith("calib=")]
    if len(dirs) != 2:
        sys.exit(__doc__)
    left_dir, right_dir = dirs
    # calibration: calib=FILE, else a bare .npz argument, else stereo_calibration.npz next to LEFT_DIR
    calib_path = calib_arg or (npz[0] if npz else
                               os.path.join(os.path.dirname(os.path.abspath(left_dir)), "stereo_calibration.npz"))
    if not os.path.isfile(calib_path):
        sys.exit(f"Calibration file not found: {calib_path}")
    print(f"calibration: {os.path.abspath(calib_path)}")
    calib = load_calibration(calib_path)
    gui = "nogui" not in [a.lower() for a in argv]

    pairs = find_pairs(left_dir, right_dir)
    if not pairs:
        sys.exit("No matching image names in the two folders.")
    if pair_arg is not None:
        pairs = [pick_pair(pairs, pair_arg)]
    print(f"{len(pairs)} pair(s) to process" + ("  (close each window to go to the next; Ctrl+C to stop)"
                                                if gui and len(pairs) > 1 else ""))

    if out_path and not all(k in opts for k in ("x0", "x1", "y0", "y1")):
        sys.exit("out= needs the box: give x0= x1= y0= y1= as well")
    out_file = None
    if out_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        out_file = open(out_path, "w", newline="")
        out_file.write(f"# box x {opts['x0']}-{opts['x1']}, y {opts['y0']}-{opts['y1']} px; "
                       f"n = {opts.get('n', 10)}; min = {opts.get('min', 5000)} mm; calibration {calib_path}\n")
        out_file.write("pair,min_z_mm,mean_lowest_n_z_mm,n_used,min_x_px,min_y_px\n")
        print(f"writing results to {os.path.abspath(out_path)}")

    results = []
    try:
        for i, (name, lp, rp) in enumerate(pairs, 1):
            print(f"\n=== [{i}/{len(pairs)}] {name} ===")
            left, right = cv2.imread(lp), cv2.imread(rp)
            if left is None or right is None:
                print("  could not read one of the images - skipped")
                continue
            r = process_pair(left, right, calib, opts, gui, title=name)
            results.append((name, r))
            plt.close("all")   # the step figures are no longer saved, so free them before the next pair
            if out_file:   # one row per pair, written straight away so a Ctrl+C keeps what is done
                out_file.write(f"{name},,,0,,\n" if r is None else
                               f"{name},{r[0]:.1f},{r[3]:.1f},{r[4]},{r[1][0]},{r[1][1]}\n")
                out_file.flush()
    finally:
        if out_file:
            out_file.close()

    # summary of the box results over all pairs
    if len(results) > 1 and any(r is not None for _, r in results):
        print("\nSummary (box):  pair   min Z (mm)   mean of n lowest Z (mm)")
        for name, r in results:
            print(f"  {name:>14}   " + ("no match" if r is None else f"{r[0]:10.1f}   {r[3]:10.1f}  (n = {r[4]})"))
    return results


def process_pair(left, right, calib, opts, gui=True, title=""):
    """Steps 1-5 for one left/right pair, then the optional box minimum Z and the step 7 GUI.
    Returns the box result from box_min_z (or None)."""
    min_dist = float(opts.get("min", 5000))   # mm: closest distance we expect; sets the search range
    num_disp = int(np.clip(16 * np.ceil(calib["f"] * calib["baseline"] / min_dist / 16), 16, 1024))
    #print(f"  searching disparities 0-{num_disp} px -> distances from {calib['f'] * calib['baseline'] / num_disp / 1000:.2f} m")

    #print("Step 1: intrinsics");  
    undistort_intrinsics(left, right, calib)
    #print("Step 2: extrinsics");  
    rect_l, rect_r = rectify_extrinsics(left, right, calib)
    h, w = rect_l.shape[:2]
    x, y = w // 2, h // 2   # image centre: pixel used for steps 3, 5 and the starting row in step 6/7
    # Step 3 No longer required: Used for initial fact finding   
    #print("Step 3: matching one pixel")
    # d = match_one_pixel(rect_l, rect_r, x, y, num_disp)
    #print(f"  best disparity at ({x}, {y}): {d} px -> Z = {calib['f'] * calib['baseline'] / max(d, 1e-6) / 1000:.2f} m")
    #print("Step 4: disparity");   
    disp = compute_disparity(rect_l, rect_r, num_disp)
    #print("Step 5: depth");       
    disparity_to_depth(disp, calib, rect_l, (x, y))

    # optional x-y box (pixels of the rectified left image): all four of x0 x1 y0 y1 are needed
    keys = ("x0", "x1", "y0", "y1")
    box, box_result = None, None
    if any(k in opts for k in keys):
        if not all(k in opts for k in keys):
            sys.exit("Give all four box arguments: x0= x1= y0= y1=")
        bx0, bx1 = sorted(int(np.clip(float(opts[k]), 0, w - 1)) for k in ("x0", "x1"))
        by0, by1 = sorted(int(np.clip(float(opts[k]), 0, h - 1)) for k in ("y0", "y1"))
        box = (bx0, bx1, by0, by1)
        n_low = max(1, int(float(opts.get("n", 10))))
        print(f"Box: minimum Z and mean of the {n_low} lowest Z")
        box_result = box_min_z(disp, calib, box, n=n_low)

    if gui:
        # Step 6 Point Cloud - Lowest Points in Box
        # print("Step 6: 3-D distance GUI (close the window to finish)")
        point_distance_gui(rect_l, disp, calib, box=box, box_result=box_result, title=title)
        # Step 7 Row Intensity GUI - R-B along a row. Manual selection of dispisarities
        # This is used for Task 4a pt 1 - diameter of the helios
        # print("Step 7: row intensity GUI (close the window to finish)")
        row_intensity_gui(rect_l, rect_r, calib, y)
    return box_result


if __name__ == "__main__":
    main(sys.argv[1:])
