"""Stereo depth, one step at a time, saving a picture after each step.

    python stereo_depth_ja.py LEFT.jpg RIGHT.jpg [CALIB.npz] [min=5000] [x=600 y=290]

Steps (each a function, each saves a figure into ./stereo_steps/):
    1. intrinsics  - undistort each camera on its own with K and D            -> 1_intrinsics.png
    2. extrinsics  - rotate both cameras into a common, row-aligned frame      -> 2_rectified.png
                     (R1/R2/P1/P2 from R and T), shown with epipolar lines
    3. matching    - for one pixel, slide along the same row in the right     -> 3_matching.png
                     image and score every shift (sum of absolute differences)
    4. disparity   - do that for every pixel (OpenCV SGBM)                     -> 4_disparity.png
    5. depth       - Z = f * B / d                                             -> 5_depth.png
    6. GUI         - both rectified images with pixel axes; pick a row (type it or click) to plot the
                     grayscale intensity along it in each image.
    7. GUI         - click two pixels A, B in the left image: each becomes a 3-D point
                     (Z = f*B/d, X = (x-cx)*Z/f, Y = (y-cy)*Z/f) and |AB| is shown in mm.
                     Add "nogui" to skip steps 6 and 7.

The calibration .npz is the one written by stereo_calibration.py (keys K1 D1 K2 D2 R T R1 R2 P1 P2 Q image_size).
If none is given, the one in the folder above the left image's folder is used.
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
    print(report)
    os.makedirs(OUT_DIR, exist_ok=True)
    txt = os.path.join(OUT_DIR, "0_calibration.txt")
    with open(txt, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"  saved {txt}")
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


# --------------------------------------------------------------------------------------------- step 1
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
    save(fig, "1_intrinsics.png")
    return und_l, und_r


# --------------------------------------------------------------------------------------------- step 2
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
    save(fig, "2_rectified.png")
    return rect_l, rect_r


# --------------------------------------------------------------------------------------------- step 3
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
    save(fig, "3_matching.png")
    return best


# --------------------------------------------------------------------------------------------- step 4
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
    save(fig, "4_disparity.png")
    return disp


# --------------------------------------------------------------------------------------------- step 5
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
    save(fig, "5_depth.png")
    return Z


# --------------------------------------------------------------------------------------------- step 6
def row_intensity_gui(rect_l, rect_r, calib, start_row=None):
    """Step 6 - interactive. Both rectified images with pixel axes; type a row (or click on either image) to plot
    the grayscale intensity along that row in each image. After rectification the two profiles should look alike,
    the right one shifted LEFT by the disparity. Click the same feature in both plots: d = x_left - x_right,
    and the depth Z = f * B / d is worked out below the plots with the calibration's f and B."""
    from matplotlib.widgets import TextBox
    plt.switch_backend("TkAgg")

    gl = cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY)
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
        a.set_xlim(0, w - 1); a.set_ylim(0, 255)
        a.set_xlabel("x (px)"); a.set_ylabel("grayscale intensity")
        a.grid(alpha=0.3)

    box = TextBox(fig.add_axes([0.12, 0.13, 0.08, 0.04]), f"row (0-{h - 1}): ", initial=str(row))
    box_xl = TextBox(fig.add_axes([0.12, 0.08, 0.08, 0.04]), f"x left (0-{w - 1}): ", initial="")
    box_xr = TextBox(fig.add_axes([0.12, 0.03, 0.08, 0.04]), f"x right (0-{w - 1}): ", initial="")

    # one cursor per intensity plot: a vertical line, a dot on the curve, a readout, and a cross on its image
    cursors = {}
    for plot_ax, img_ax, gray, colour in ((ax_pl, ax_l, gl, "tab:blue"), (ax_pr, ax_r, gr, "tab:red")):
        cursors[plot_ax] = dict(
            gray=gray, x=None,
            vline=plot_ax.axvline(0, color="k", lw=0.8, ls="--", visible=False),
            dot=plot_ax.plot([], [], "o", color=colour, mec="k", ms=6)[0],
            text=plot_ax.text(0.01, 0.97, "", transform=plot_ax.transAxes, va="top", fontsize=10,
                              bbox=dict(boxstyle="round", fc="white", ec="0.6")),
            mark=img_ax.plot([], [], "+", color="cyan", ms=14, mew=2)[0])
    state = {"row": row}

    # Z = f * B / d, from the two cursors' x coordinates
    f, B = calib["f"], calib["baseline"]
    depth_text = fig.text(0.27, 0.02, "", fontsize=11, family="monospace", va="bottom",
                          bbox=dict(boxstyle="round", fc="#fff8e0", ec="0.6"))

    def update_depth():
        xl, xr = cursors[ax_pl]["x"], cursors[ax_pr]["x"]
        head = f"f = P1[0,0] = {f:.2f} px     B = |T| = {B:.2f} mm"
        if xl is None or xr is None:
            depth_text.set_text(head + "\nclick the same feature in the LEFT and the RIGHT plot to get d and Z")
            return
        d = xl - xr
        if d <= 0:
            depth_text.set_text(head + f"\nd = x_left - x_right = {xl} - {xr} = {d} px  "
                                "-> must be > 0 (the right x should be smaller)")
            return
        Z = f * B / d
        depth_text.set_text(head + f"\nd = x_left - x_right = {xl} - {xr} = {d} px\n"
                            f"Z = f*B/d = {f:.2f} x {B:.2f} / {d} = {Z:.0f} mm = {Z / 1000:.2f} m")

    def draw_cursor(c):
        if c["x"] is None:
            return
        x, r = c["x"], state["row"]
        v = int(c["gray"][r, x])
        c["vline"].set_xdata([x, x]); c["vline"].set_visible(True)
        c["dot"].set_data([x], [v])
        c["mark"].set_data([x], [r])
        c["text"].set_text(f"x = {x} px\nintensity = {v}")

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

    x_boxes = {ax_pl: box_xl, ax_pr: box_xr}

    def set_cursor(plot_ax, x):
        c = cursors[plot_ax]
        c["x"] = int(np.clip(round(x), 0, w - 1))
        draw_cursor(c)
        update_depth()
        if x_boxes[plot_ax].text != str(c["x"]):
            x_boxes[plot_ax].set_val(str(c["x"]))   # keeps the box in step with clicks
        fig.canvas.draw_idle()

    def on_submit_x(plot_ax):
        def handler(text):
            try:
                set_cursor(plot_ax, float(text))
            except ValueError:
                pass
        return handler

    def on_click(event):
        if event.xdata is None or event.ydata is None or getattr(fig.canvas.toolbar, "mode", "") != "":
            return
        if event.inaxes in (ax_l, ax_r):
            set_row(round(event.ydata))
        elif event.inaxes in cursors:
            set_cursor(event.inaxes, event.xdata)

    box.on_submit(on_submit)
    box_xl.on_submit(on_submit_x(ax_pl))
    box_xr.on_submit(on_submit_x(ax_pr))
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.suptitle("Step 6 - intensity along one row (type a row and press Enter, or click an image; "
                 "type an x or click a plot for a cursor)")
    set_row(row)
    fig._keep = (box, box_xl, box_xr)   # keep the widgets alive while the window is open
    plt.show()


# --------------------------------------------------------------------------------------------- step 7
def point_distance_gui(rect_l, disp, calib, win=7):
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
    ax_img.imshow(rgb(rect_l)); ax_img.set_title("rectified left: click two points")
    im = ax_d.imshow(np.where(disp > 0, disp, np.nan), cmap="turbo")
    fig.colorbar(im, ax=ax_d, fraction=0.03, label="disparity (px)")
    ax_d.set_title("disparity (blank = no match)")
    for a in (ax_img, ax_d):
        a.set_xlabel("x (px)"); a.set_ylabel("y (px)")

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
    fig.suptitle("Step 7 - 3-D distance between two pixels of the left image")
    redraw()
    plt.show()


# --------------------------------------------------------------------------------------------- main
def main(argv):
    opts = dict(a.lower().split("=", 1) for a in argv if re.fullmatch(r"(min|x|y)=\d+(\.\d+)?", a.lower()))
    imgs = [a for a in argv if a.lower().endswith((".jpg", ".jpeg", ".png"))]
    npz = [a for a in argv if a.lower().endswith(".npz")]
    if len(imgs) != 2:
        sys.exit(__doc__)
    calib_path = npz[0] if npz else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(imgs[0]))),
                                                 "stereo_calibration.npz")
    left, right = cv2.imread(imgs[0]), cv2.imread(imgs[1])
    if left is None or right is None:
        sys.exit("Could not read one of the images.")

    calib = load_calibration(calib_path)
    min_dist = float(opts.get("min", 5000))   # mm: closest distance we expect; sets the search range
    num_disp = int(np.clip(16 * np.ceil(calib["f"] * calib["baseline"] / min_dist / 16), 16, 1024))
    print(f"  searching disparities 0-{num_disp} px -> distances from {calib['f'] * calib['baseline'] / num_disp / 1000:.2f} m")

    print("Step 1: intrinsics");  undistort_intrinsics(left, right, calib)
    print("Step 2: extrinsics");  rect_l, rect_r = rectify_extrinsics(left, right, calib)
    h, w = rect_l.shape[:2]
    x, y = int(opts.get("x", w // 2)), int(opts.get("y", h // 2))
    print("Step 3: matching one pixel")
    d = match_one_pixel(rect_l, rect_r, x, y, num_disp)
    print(f"  best disparity at ({x}, {y}): {d} px -> Z = {calib['f'] * calib['baseline'] / max(d, 1e-6) / 1000:.2f} m")
    print("Step 4: disparity");   disp = compute_disparity(rect_l, rect_r, num_disp)
    print("Step 5: depth");       disparity_to_depth(disp, calib, rect_l, (x, y))
    if "nogui" not in [a.lower() for a in argv]:
        print("Step 6: row intensity GUI (close the window to finish)")
        row_intensity_gui(rect_l, rect_r, calib, y)
        print("Step 7: 3-D distance GUI (close the window to finish)")
        point_distance_gui(rect_l, disp, calib)


if __name__ == "__main__":
    main(sys.argv[1:])
