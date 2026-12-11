#!/usr/bin/env python3
"""
AO segmentation (single file), version 2: two-stage random forest -> candidate ellipses (Canny + RANSAC and blob fits)
-> learned ellipse pick. Classical only: hand-made colour + texture features, random forests, geometry.
No deep learning, no GrabCut.

Grouped 5-fold cross-validation on Dataset_25 (all 355 images): mean IoU 0.966
(Easy 0.987, Medium 0.975, Hard 0.948); version 1 scored 0.934 on the same folds.

What v2 adds to the v1 pipeline described below
  * stage-2 forest: a second forest sees the same pixel features PLUS context from the stage-1 map (the map smoothed at
    3 scales, local maximum, distance to the centre of the confident region, its size). It removes halos around the
    AO and fills cloudy / hazy gaps. Trained on out-of-fold stage-1 maps, so it learns from realistic maps.
  * learned ellipse pick: every candidate ellipse (thresholds 0.3-0.85, blobs and convex hulls, blob fit and
    Canny+RANSAC fit) is described by 23 numbers (soft IoU, rim edge coverage, colour contrast, mean probability inside
    and just outside, size, aspect, ...). An extra-trees regressor predicts each candidate's IoU; the best one wins.
  * --ao sun uses the v1 path (stage-1 forest + hand-tuned pick) by default: v2's extra learning is specific to the
    Earth scenes and on the Sun photo it let the Sun's shadow in. Override with --pipeline v2.
  * older model files (v1, a single forest) still work with segment; train --legacy makes a v1 model.

Timing on 4 cores: train about 25 min (it builds out-of-fold maps internally), segment about 10 s per image,
cv about 1.8 h.

Why a classifier: a single colour threshold can't say that white clouds and brown land belong to the
Earth while white walls and grey glass don't. Local texture (cloud detail vs smooth walls) plus colour
relative to the rest of the image (robust to haze / lighting) can, and a random forest learns the
combination from the GT masks.

v1 Pipeline per image
  1. Features per pixel (at 1/4 resolution): Lab, YCrCb Cr/Cb, HSV saturation + hue vector,
     local std of lightness at 3 window sizes (texture), local mean colour at 3 sizes, local edge
     energy at 2 sizes, and every colour channel minus the image's median (lighting / haze invariance).
  2. Random forest -> probability that each pixel is the AO, lightly smoothed.
  3. Thresholds 0.5 / 0.7 / 0.85 -> blob candidates (several closing/opening sizes + convex hull), holes
     filled. Outline along the image border / black padding is ignored, so a cut-off AO still fits.
  4. Canny edges near each candidate's free outline -> RANSAC ellipse (support measured on the visible
     rim). Both the edge ellipse and the blob ellipse of every candidate go into one pool.
  5. Pick: the ellipse with the best soft IoU against probability^2 (confident pixels count most),
     with a bonus for rim pixels lying on Canny edges.
  6. Final mask = filled ellipse, clipped to the frame.

HOW TO USE  (one file, four modes; needs: python3, opencv-python, numpy, scikit-learn, joblib)

  The first word after the script name picks the mode:  cv | train | segment | view

  Folder layout it reads (--data):
    Dataset_25/Easy/images/*.png    Dataset_25/Easy/masks/*.png     (same for Medium, Hard)
    or just a plain folder of images, e.g. my_images/*.jpg  (masks optional)

  Where it writes (--out, default results_rf):
    results_rf/<Easy|Medium|Hard>/masks/<name>.png    <- the binary masks (0 / 255)
    results_rf/<split>/panels/<name>.jpg              <- image | probability | result picture
    results_rf/<split>/prob/<name>.png                <- forest probability map
    results_rf/metrics.csv, summary.txt               <- IoU etc. (only if GT masks exist)

  STEP A - check how good it is (optional, ~1.8 h for v2, ~10 min with --legacy). Trains 5 times on 4/5 of the frames and tests
           on the held-out 1/5, so every score is on images the model never saw:
      python ao_segment.py cv --data Dataset_25 --out results_cv

  STEP B - train the final model once on ALL of Dataset_25 (~25 min for v2). Writes ao_rf.joblib:
      python ao_segment.py train --data Dataset_25 --model ao_rf.joblib

  STEP C - make masks for any images with that model (~10 s per image):
      python ao_segment.py segment --data my_images --model ao_rf.joblib --out results_new

  STEP D - look through the saved masks in a window (any time after A or C):
      python ao_segment.py view --data my_images --out results_new
      (use the same --data and --out as the run that made the masks)

  Handy extras
      --show          add to cv or segment to open the viewer as soon as it finishes
      --worst-first   viewer starts at the lowest-IoU image (needs GT masks)
      --ao sun        for the Sun. Uses the EARTH model as it is (no Sun masks, no retraining): each image's
                      hue is rotated by 85 so the orange Sun looks Earth-blue before the forest sees it.
                        python ao_segment.py segment --ao sun --data sun_images --model ao_rf.joblib --out results_sun
                      (--hue-shift N to change the rotation; 85 ~ Earth hue 102 minus Sun hue 16; 75-90 all work on the test photo)

  Viewer keys:  d / right / space = next     a / left = previous    m = overlay / side-by-side / mask
                g = GT outline on/off        o = sort by IoU         s = screenshot (to <out>/screenshots)
                h = print keys               q / Esc = quit          trackbar = jump to an image
"""
import argparse, csv, glob, os, sys
import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier


# ================================================================ GEOMETRY + CANDIDATE SELECTION

# AO reference colours in OpenCV YCrCb (Y, Cr, Cb); only Cr, Cb are used
REFS = {"earth": (138, 107, 157),   # blue Gaia Earth
        "sun": (192, 161, 84)}      # orange Sun (median of the Sun photo)


def args_(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ao", choices=list(REFS), default="earth")
    p.add_argument("--ref-crcb", type=int, nargs=2, default=None, help="override AO reference colour (Cr Cb)")
    p.add_argument("--blur", type=int, default=9)
    p.add_argument("--space", choices=["ycrcb", "lab", "hsv", "rf"], default="ycrcb", help="colour space (single-space mode)")
    p.add_argument("--spaces", nargs="+", choices=["ycrcb", "lab", "hsv", "rf"], default=["ycrcb", "lab", "hsv"],
                   help="colour spaces that each propose an AO; the final pick is by rim edges x colour contrast")
    p.add_argument("--size-prior", type=float, default=0.5, help="exponent of the area prior in the final pick (0 = off)")
    p.add_argument("--rf-dir", default=None, help="folder of random-forest probability maps <split>/<name>.png (adds the 'rf' candidate)")
    p.add_argument("--rf-thr", type=float, default=0.5)
    p.add_argument("--rf-thrs", type=float, nargs="+", default=[0.5, 0.7, 0.85], help="forest mode: probability thresholds tried")
    p.add_argument("--rf-smooth", type=float, default=0.006, help="forest mode: Gaussian smoothing of the map, as a fraction of image size")
    p.add_argument("--rf-select", choices=["softiou", "colour"], default="softiou", help="forest mode: how the final ellipse is chosen")
    p.add_argument("--soft-gamma", type=float, default=2.0, help="forest mode: probability ^ gamma in the soft IoU (>1 = trust only confident pixels)")
    p.add_argument("--soft-norm", type=int, default=1, help="forest mode: rescale the map to its 99.5th percentile before the soft IoU")
    p.add_argument("--min-core", type=float, default=0.3,
                   help="forest mode: if (pixels with p>0.85)/(pixels with p>0.5) is below this, use the plain pick")
    p.add_argument("--edge-bonus", type=float, default=0.3, help="forest mode: weight of rim edge coverage in the final pick")
    p.add_argument("--no-hull", dest="hull", action="store_false", help="don't add the convex-hull candidate")
    p.add_argument("--chroma-scale", type=float, default=35, help="Cr/Cb distance that maps to colour score 0")
    p.add_argument("--otsu-offset", type=int, default=0, help="shift of the Otsu threshold (+ = stricter)")
    p.add_argument("--enhance", choices=["auto", "on", "off"], default="auto", help="chroma contrast stretch for hazy frames")
    p.add_argument("--low-contrast", type=float, default=15, help="auto: stretch when the colour spread is below this")
    p.add_argument("--target-spread", type=float, default=40)
    p.add_argument("--haze-score", choices=["distance", "direction"], default="direction",
                   help="hazy frames: distance to the AO colour, or shift in the AO's hue direction")
    p.add_argument("--canny", type=int, nargs=2, default=(40, 120))
    p.add_argument("--edge-band", type=float, default=0.15, help="keep edges within this fraction of the radius of the blob outline")
    p.add_argument("--ransac-iters", type=int, default=500)
    p.add_argument("--inlier-tol", type=float, default=0.03, help="inlier distance as a fraction of the radius")
    p.add_argument("--min-support", type=float, default=0.35, help="min fraction of the VISIBLE ellipse rim covered by edges")
    p.add_argument("--min-agree", type=float, default=0.5, help="RANSAC ellipse must overlap the colour blob's ellipse by this IoU")
    p.add_argument("--n-cands", type=int, default=3, help="colour blobs checked against the edges")
    p.add_argument("--max-aspect", type=float, default=3.0)
    p.add_argument("--min-area", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


# ---------------------------------------------------------------- data
def collect(root):
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    def files(d):
        return sorted(f for f in glob.glob(os.path.join(d, "*")) if os.path.splitext(f)[1].lower() in exts)
    splits = [s for s in ("Easy", "Medium", "Hard") if os.path.isdir(os.path.join(root, s))]
    dirs = [(s, os.path.join(root, s)) for s in splits] or [(os.path.basename(os.path.normpath(root)), root)]
    items = []
    for s, d in dirs:
        imd = os.path.join(d, "images") if os.path.isdir(os.path.join(d, "images")) else d
        md = os.path.join(d, "masks")
        for f in files(imd):
            m = glob.glob(os.path.join(md, os.path.splitext(os.path.basename(f))[0] + ".*"))
            items.append((s, f, m[0] if m else None))
    return items


def valid_mask(img):
    """image pixels that are real: excludes black padding and black occluder patches."""
    return cv2.erode((img.max(axis=2) > 8).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0


def border_zone(valid):
    """pixels on/near the frame edge or next to padding/occluders: outline there is not the AO's rim."""
    h, w = valid.shape
    z = cv2.dilate((~valid).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    z[:4, :] = z[-4:, :] = True
    z[:, :4] = z[:, -4:] = True
    return z


# ---------------------------------------------------------------- 1-2 colour
# reference colours for the other colour spaces (2 chroma channels, 128 = neutral grey)
REFS_LAB = {"earth": (128, 100), "sun": (140, 171)}     # a*, b*
REFS_HSV = {"earth": (105, 130), "sun": (17, 140)}      # H (0-180), S (0-255) -> converted below
RF_PROB = [None]   # set per image when the "rf" candidate is used
SCALES = {"ycrcb": 35.0, "lab": 45.0, "hsv": 60.0}


def chroma(blur, space):
    """two chroma channels with neutral grey at (128,128), so the same distance/Otsu/haze logic works."""
    if space == "ycrcb":
        return cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb).astype(np.float32)[..., 1:]
    if space == "lab":
        return cv2.cvtColor(blur, cv2.COLOR_BGR2Lab).astype(np.float32)[..., 1:]
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv_xy(hsv[..., 0], hsv[..., 1])


def hsv_xy(h, s):
    t = h * (2 * np.pi / 180)
    return np.stack([128 + 127 * (s / 255) * np.cos(t), 128 + 127 * (s / 255) * np.sin(t)], -1).astype(np.float32)


def space_ref(space, ao, ycrcb_ref):
    if space == "ycrcb":
        return ycrcb_ref
    if space == "lab":
        return REFS_LAB[ao]
    h, s = REFS_HSV[ao]
    return tuple(hsv_xy(np.float32(h), np.float32(s)))


def colour_mask(img, valid, a, ref, space=None):
    space = space or a.space
    if space.startswith("rf"):
        # probability map from the texture-aware random forest (rf_segment.py); threshold 0.5
        p = RF_PROB[0]
        h, w = valid.shape
        prob = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        if a.rf_smooth > 0:      # smooth the forest's map so a fragmented AO (haze, glass) becomes one blob
            sig = a.rf_smooth * min(h, w)
            prob = cv2.GaussianBlur(prob, (0, 0), sig)
        prob[~valid] = 0
        blur = cv2.GaussianBlur(img, (a.blur, a.blur), 0)
        thr = a.rf_thr if space == "rf" else 0.5
        return ((prob > thr) & valid).astype(np.uint8) * 255, prob, blur, False
    ref = space_ref(space, a.ao, ref)
    blur = cv2.GaussianBlur(img, (a.blur, a.blur), 0)
    c = chroma(blur, space)
    med = np.median(c[valid], axis=0)
    dev = c - med
    spread = np.percentile(np.hypot(dev[..., 0], dev[..., 1])[valid], 95)
    stretched = False
    if a.enhance == "on" or (a.enhance == "auto" and spread < a.low_contrast):
        c = np.clip(128 + dev * (a.target_spread / max(spread, 1e-3)), 0, 255)
        stretched = True
    if stretched and a.haze_score == "direction":
        # after the stretch the AO is only *shifted towards* the reference hue, not at it: score by how far
        # each pixel moved from the haze colour in the AO's hue direction
        u = np.float32([ref[0] - 128, ref[1] - 128]); u /= np.linalg.norm(u) + 1e-6
        proj = (c[..., 0] - 128) * u[0] + (c[..., 1] - 128) * u[1]
        score = np.clip(proj / a.target_spread, 0, 1)
    else:
        d = np.hypot(c[..., 0] - ref[0], c[..., 1] - ref[1])
        score = np.clip(1 - d / (a.chroma_scale if space == "ycrcb" else SCALES[space]), 0, 1)
    s8 = (score * 255).astype(np.uint8)
    t, _ = cv2.threshold(s8[valid].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = ((s8 > t + a.otsu_offset) & valid).astype(np.uint8) * 255
    return m, score, blur, stretched


# ---------------------------------------------------------------- 3 blob choice
def free_outline(c, bz):
    """contour points that are NOT on the frame border / padding: the AO's real rim."""
    p = c.reshape(-1, 2)
    keep = ~bz[p[:, 1], p[:, 0]]
    return p[keep]


def clipped_ellipse_area(e, shape):
    m = np.zeros(shape, np.uint8)
    draw_e(m, e, 1, -1)
    return int(m.sum())


def pick_blob(m, score, valid, bz, a):
    """Close small gaps, try a few opening sizes, score each blob by
       fill   = blob area / area of its free-outline ellipse inside the image (1 = fills an ellipse)
       x solidity x sqrt(area) x colour confidence. Returns the top --n-cands distinct candidates
       as [(score, filled blob, free-outline ellipse)]; the edge step makes the final choice."""
    h, w = m.shape
    k = max(3, int(round(min(h, w) / 160)) | 1)
    se = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    cands = []
    # closing merges an AO broken up by its own texture (close-ups: white clouds / brown land are not
    # blue); opening cuts an AO free from same-coloured background. Try several of each.
    for kc, ko in [(3 * k, k), (3 * k, 3 * k), (3 * k, 7 * k), (9 * k, 3 * k), (21 * k, 7 * k)]:
        mk = cv2.morphologyEx(m, cv2.MORPH_CLOSE, se(kc))
        mk = cv2.morphologyEx(mk, cv2.MORPH_OPEN, se(ko))
        n, lbl, st, _ = cv2.connectedComponentsWithStats(mk)
        for i in range(1, n):
            area = st[i, cv2.CC_STAT_AREA]
            if area < a.min_area * h * w:
                continue
            bm = (lbl == i).astype(np.uint8) * 255
            c = max(cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
            fill_c = np.zeros_like(bm); cv2.drawContours(fill_c, [c], -1, 255, -1)
            farea = int((fill_c > 0).sum())
            arc = free_outline(c, bz)
            if len(arc) < 0.15 * len(c) or len(arc) < 10:
                continue
            try:
                e = cv2.fitEllipse(arc.astype(np.float32))
            except cv2.error:
                continue
            if not np.all(np.isfinite(e[1])) or min(e[1]) < 4 or max(e[1]) / max(min(e[1]), 1e-6) > a.max_aspect:
                continue
            ea = clipped_ellipse_area(e, (h, w))
            if ea <= 0:
                continue
            inter = int(((fill_c > 0) & draw_mask(e, (h, w))).sum())
            fill = inter / (farea + ea - inter + 1e-6)              # IoU(blob, its own ellipse)
            solidity = farea / (cv2.contourArea(cv2.convexHull(c)) + 1e-6)
            conf = float(score[fill_c > 0].mean())
            s = fill * min(solidity, 1.0) * conf * np.sqrt(farea)
            cands.append((s, fill_c, e))
    # rank, drop near-duplicates (same blob found at several morphology scales)
    cands.sort(key=lambda t: -t[0])
    out = []
    for s, b, e in cands:
        if all(((b > 0) & (o[1] > 0)).sum() / max(((b > 0) | (o[1] > 0)).sum(), 1) < 0.8 for o in out):
            out.append((s, b, e))
        if len(out) == a.n_cands:
            break
    return out


# ---------------------------------------------------------------- 4-5 Canny + RANSAC
def ellipse_dist(pts, e):
    (cx, cy), (A, B), ang = e
    t = np.deg2rad(ang)
    x, y = pts[:, 0] - cx, pts[:, 1] - cy
    xr = x * np.cos(t) + y * np.sin(t)
    yr = -x * np.sin(t) + y * np.cos(t)
    a, b = A / 2 + 1e-6, B / 2 + 1e-6
    return np.abs(np.sqrt((xr / a) ** 2 + (yr / b) ** 2) - 1) * np.sqrt(a * b)


def visible_rim(e, bz, shape):
    """number of ellipse-rim pixels that fall inside the usable image (not border / padding)."""
    rim = np.zeros(shape, np.uint8)
    draw_e(rim, e, 1, 1)
    return int((rim.astype(bool) & ~bz).sum())


def ransac_ellipse(pts, r0, bz, shape, a, rng):
    if len(pts) < 10:
        return None, 0.0
    tol = max(2.0, a.inlier_tol * r0)
    best, best_n = None, -1
    for _ in range(a.ransac_iters):
        s = pts[rng.choice(len(pts), 5, replace=False)].astype(np.float32)
        try:
            e = cv2.fitEllipse(s)
        except cv2.error:
            continue
        if not np.all(np.isfinite(e[0])) or not np.all(np.isfinite(e[1])) or min(e[1]) < 4 \
                or max(e[1]) > 8 * r0 or max(e[1]) / max(min(e[1]), 1e-6) > a.max_aspect:
            continue
        n = int((ellipse_dist(pts, e) < tol).sum())
        if n > best_n:
            best, best_n = e, n
    if best is None:
        return None, 0.0
    inl = pts[ellipse_dist(pts, best) < tol].astype(np.float32)
    if len(inl) >= 5:
        try:
            e2 = cv2.fitEllipse(inl)
            if np.all(np.isfinite(e2[1])) and max(e2[1]) / max(min(e2[1]), 1e-6) <= a.max_aspect:
                best = e2
        except cv2.error:
            pass
    # support: rim pixels with an edge on them / rim pixels that are visible in the frame
    on = np.zeros(shape, np.uint8)
    q = pts[ellipse_dist(pts, best) < tol]
    on[q[:, 1], q[:, 0]] = 1
    rim = np.zeros(shape, np.uint8); draw_e(rim, best, 1, 3)
    covered = int((cv2.dilate(on, np.ones((3, 3), np.uint8)) & rim & ~bz).sum()) / 3.0
    sup = min(1.0, covered / max(visible_rim(best, bz, shape), 1))
    return best, sup


def fit(blob, blob_e, blur, valid, bz, a, rng):
    h, w = blob.shape
    c = max(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    r0 = np.sqrt(max(blob_e[1][0] * blob_e[1][1], 1)) / 2
    grey = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(grey, *a.canny)
    edges[bz] = 0
    # band around the blob's free outline AND its own ellipse (covers rim the colour mask missed)
    guide = np.zeros_like(blob)
    arc = free_outline(c, bz)
    guide[arc[:, 1], arc[:, 0]] = 255
    draw_e(guide, blob_e, 255, 1)
    band = max(3, int(a.edge_band * r0))
    near = cv2.dilate(guide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1))) > 0
    ys, xs = np.nonzero((edges > 0) & near)
    pts = np.c_[xs, ys]
    if len(pts) > 3000:
        pts = pts[rng.choice(len(pts), 3000, replace=False)]
    e, sup = ransac_ellipse(pts, r0, bz, (h, w), a, rng)
    if e is not None and sup >= a.min_support:
        # the edge ellipse must describe the same object as the colour blob (stops RANSAC locking onto
        # a few straight edges, a glare line or a small patch inside the AO)
        em, bm = draw_mask(e, (h, w)), draw_mask(blob_e, (h, w))
        agree = (em & bm).sum() / max((em | bm).sum(), 1)
        if agree >= a.min_agree:
            return e, "ransac_ellipse", sup, edges
    return blob_e, "blob_free_arc_fit", sup, edges


# ---------------------------------------------------------------- drawing / output
def draw_e(im, e, colour, thick):
    (cx, cy), (A, B), ang = e
    cv2.ellipse(im, (int(round(cx)), int(round(cy))), (max(1, int(round(A / 2))), max(1, int(round(B / 2)))),
                float(ang), 0, 360, colour, thick)


def draw_mask(e, shape):
    m = np.zeros(shape, np.uint8); draw_e(m, e, 1, -1); return m.astype(bool)


def panel(img, m, blob, edges, e, final, method, iou, stretched):
    def lab(im, t):
        im = im.copy(); cv2.putText(im, t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2); return im
    a = img.copy()
    a[m > 0] = (0.55 * a[m > 0] + (0, 110, 0)).astype(np.uint8)
    if blob is not None:
        cs = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cv2.drawContours(a, cs, -1, (255, 255, 0), 2)
    if edges is not None:
        a[edges > 0] = (0, 0, 255)
    b = img.copy(); b[final > 0] = (0.5 * b[final > 0] + (0, 0, 127)).astype(np.uint8)
    if e is not None:
        draw_e(b, e, (0, 255, 255), 2)
    t1 = "colour+Otsu" + (" (haze stretch)" if stretched else "") + " / blob (cyan) / Canny (red)"
    t2 = f"final: {method}" + (f"  IoU {iou:.2f}" if iou is not None else "")
    p = np.hstack([lab(img, "input"), lab(a, t1), lab(b, t2)])
    return cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2))


def hull_candidate(m, valid, bz, a):
    """For a big AO whose colour breaks into pieces (white clouds / brown land are not 'Earth-blue'):
    the convex hull of all sizeable colour fragments, as one blob. The edge step and the final
    selection decide whether it is better than the single-blob candidates."""
    h, w = m.shape
    k = max(3, int(round(min(h, w) / 160)) | 1)
    se = lambda s: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    mk = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, se(k)), cv2.MORPH_CLOSE, se(3 * k))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mk)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 0.002 * h * w]
    if not keep:
        return None
    pts = np.column_stack(np.nonzero(np.isin(lbl, keep)))[:, ::-1].astype(np.int32)
    hull = cv2.convexHull(pts)
    blob = np.zeros((h, w), np.uint8); cv2.fillPoly(blob, [hull.reshape(-1, 2)], 255)
    blob[~valid] = 0
    c = max(cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    arc = free_outline(c, bz)
    if len(arc) < 10:
        return None
    try:
        e = cv2.fitEllipse(arc.astype(np.float32))
    except cv2.error:
        return None
    if not np.all(np.isfinite(e[1])) or min(e[1]) < 4 or max(e[1]) / max(min(e[1]), 1e-6) > a.max_aspect:
        return None
    return blob, e


def select_score(e, img, blur, valid, bz, cache):
    """How much does this ellipse look like the AO's outline, independent of the colour space that
    proposed it?  rim edge coverage (fraction of the visible rim lying on Canny edges)
    x inside/outside colour contrast (Fisher distance between the ellipse's interior and a ring just
    outside it, in Cr, Cb, a*, b* and a little lightness)."""
    h, w = valid.shape
    if "edd" not in cache:
        g = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        ed = cv2.Canny(g, 40, 120); ed[bz] = 0
        cache["edd"] = cv2.dilate(ed, np.ones((5, 5), np.uint8)) > 0
        ycc = cv2.cvtColor(blur, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2Lab).astype(np.float32)
        cache["F"] = np.concatenate([ycc[..., 1:], lab[..., 1:], ycc[..., :1] * 0.3], -1)
    pm = draw_mask(e, (h, w))
    if pm.sum() < 50:
        return 0.0, 0.0, 0.0
    er = cv2.erode(pm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    rim = pm & ~er & ~bz
    rr = max(int(np.sqrt(pm.sum() / np.pi) * 0.25), 4)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
    ring = (cv2.dilate(pm.astype(np.uint8), se) > 0) & ~pm & valid
    inn = (cv2.erode(pm.astype(np.uint8), se) > 0) & valid
    if not inn.any():
        inn = pm & valid
    cov = float(cache["edd"][rim].mean()) if rim.any() else 0.0
    if ring.sum() > 20 and inn.sum() > 20:
        A, B = cache["F"][inn], cache["F"][ring]
        mu = np.abs(A.mean(0) - B.mean(0)); sd = np.sqrt(A.var(0) + B.var(0)) + 1e-3
        fisher = float(np.sqrt(((mu / sd) ** 2).sum()))
    else:
        fisher = 0.0
    return cov * fisher, cov, fisher


def soft_iou(prob_s, valid_s, e, shape_full):
    """IoU between an ellipse and the forest's probability map (soft: probabilities count fractionally).
    Computed at low resolution, only over real image pixels."""
    hs, ws = prob_s.shape
    sx, sy = ws / shape_full[1], hs / shape_full[0]
    (cx, cy), (A, B), ang = e
    E = np.zeros((hs, ws), np.uint8)
    cv2.ellipse(E, (int(round(cx * sx)), int(round(cy * sy))), (max(1, int(round(A * sx / 2))), max(1, int(round(B * sy / 2)))),
                float(ang), 0, 360, 1, -1)
    E = E.astype(bool) & valid_s
    inter = prob_s[E].sum()
    return float(inter / (E.sum() + prob_s[valid_s & ~E].sum() + 1e-6))


def segment_rf(img, a, ref, rng):
    """Forest mode: every candidate ellipse (edge RANSAC fit and blob fit, from several probability
    thresholds, blob sizes and the convex hull) goes into one pool; the winner is the ellipse that best
    matches the probability map (soft IoU), with a bonus for rim pixels lying on Canny edges."""
    h, w = img.shape[:2]
    valid = valid_mask(img)
    bz = border_zone(valid)
    pool = []
    base = None
    for thr in a.rf_thrs:
        a.rf_thr = thr
        m, prob, blur, _ = colour_mask(img, valid, a, ref, "rf")
        if base is None:
            base = (m, prob, blur)
        for s, b, be in pick_blob(m, prob, valid, bz, a):
            r = fit(b, be, blur, valid, bz, a, rng)
            if r[1] == "ransac_ellipse":
                pool.append((f"rf{thr}", r[0], "ransac_ellipse", r[2], r[3], b, m, False))
            pool.append((f"rf{thr}", be, "blob_free_arc_fit", r[2], r[3], b, m, False))
        if a.hull:
            hc = hull_candidate(m, valid, bz, a)
            if hc is not None:
                r = fit(hc[0], hc[1], blur, valid, bz, a, rng)
                if r[1] == "ransac_ellipse":
                    pool.append((f"rf{thr}+hull", r[0], "ransac_ellipse", r[2], r[3], hc[0], m, False))
                pool.append((f"rf{thr}+hull", hc[1], "blob_free_arc_fit", r[2], r[3], hc[0], m, False))
    if not pool:
        return None, "none", None
    m, prob, blur = base
    vs = cv2.resize(valid.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_NEAREST) > 0
    ps = cv2.resize(prob, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    if a.soft_norm:     # hazy / glass frames: the forest is less sure everywhere; rescale to its own maximum
        ps = np.clip(ps / max(np.percentile(ps[vs], 99.5), 1e-3), 0, 1)
    ps = ps ** a.soft_gamma
    cache = {}
    best, best_s = None, -1
    for p_ in pool:
        if p_[1] is None or not np.all(np.isfinite(p_[1][0])) or not np.all(np.isfinite(p_[1][1])):
            continue
        si = soft_iou(ps, vs, p_[1], (h, w))
        _, cov, _ = select_score(p_[1], img, blur, valid, bz, cache)
        s = si * (1 + a.edge_bonus * cov)
        if s > best_s:
            best, best_s = p_, s
    if best is None:
        return None, "none", None
    best = (best[0], best[1], best[2], best[3], best[4], best[5], m, False)
    return best[1], f"{best[0]}:{best[2]}", best


def segment(img, a, ref, rng):
    """returns final ellipse, method label, details for the panel."""
    if list(a.spaces) == ["rf"] and a.rf_select == "softiou":
        # low-confidence map (glass / heavy haze: few pixels the forest is sure about): the soft-IoU pick
        # over-trusts the few confident specks, so use the plain pick (edges x colour contrast) instead
        p8 = RF_PROB[0]
        vv = cv2.resize(valid_mask(img).astype(np.uint8), (p8.shape[1], p8.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        pv = p8[vv].astype(np.float32) / 255
        core = (pv > 0.85).sum() / max((pv > 0.5).sum(), 1)
        if core >= a.min_core:
            return segment_rf(img, a, ref, rng)
        saved = (a.rf_select, a.rf_smooth, a.rf_thr, a.max_aspect)
        a.rf_select, a.rf_smooth, a.rf_thr, a.max_aspect = "colour", 0.0, 0.5, 3.0
        try:
            return segment(img, a, ref, rng)
        finally:
            a.rf_select, a.rf_smooth, a.rf_thr, a.max_aspect = saved
    h, w = img.shape[:2]
    valid = valid_mask(img)
    bz = border_zone(valid)
    spaces = a.spaces
    pool = []          # (label, ellipse, method, sup, edges, blob, colour mask, stretched)
    blur = None
    for sp in spaces:
        m, score, blur, stretched = colour_mask(img, valid, a, ref, sp)
        cands = pick_blob(m, score, valid, bz, a)
        best_key, best = None, None
        # within one colour space: colour score x (0.5 + edge support)
        for rank, (s, b, be) in enumerate(cands):
            r = fit(b, be, blur, valid, bz, a, rng)
            key = (s * (0.5 + (r[2] if r[1] == "ransac_ellipse" else 0)), -rank)
            if best_key is None or key > best_key:
                best_key, best = key, (sp, r[0], r[1], r[2], r[3], b, m, stretched)
        if best is not None:
            pool.append(best)
        if a.hull:
            hc = hull_candidate(m, valid, bz, a)
            if hc is not None:
                r = fit(hc[0], hc[1], blur, valid, bz, a, rng)
                pool.append((sp + "+hull", r[0], r[1], r[2], r[3], hc[0], m, stretched))
    if not pool:
        return None, "none", None
    # hazy frame: the colour contrast is too faint for the selector below; trust the haze-stretched
    # (direction-scored) YCrCb result
    for p_ in pool:
        if p_[7] and p_[0] == "ycrcb" and p_[1] is not None:
            return p_[1], f"{p_[0]}:{p_[2]}", p_
    # across colour spaces / candidates: rim edge coverage x inside-outside colour contrast
    cache = {}
    scored = [(select_score(p[1], img, blur, valid, bz, cache)[0], p) for p in pool if p[1] is not None]
    if not scored:
        return None, "none", None
    # mild size prior: an ellipse around one cloud/ocean patch inside the AO can have sharp edges and
    # high contrast; prefer the candidate that explains more of the image unless it is clearly worse
    areas = [draw_mask(p_[1], (h, w)).sum() for _, p_ in scored]
    amax = max(max(areas), 1)
    scored = [(s_ * (ar / amax) ** a.size_prior, p_) for (s_, p_), ar in zip(scored, areas)]
    s, best = max(scored, key=lambda t: t[0])
    return best[1], f"{best[0]}:{best[2]}", best


# ================================================================ RANDOM FOREST + DRIVER
CG = sys.modules[__name__]   # geometry helpers above live in this same file

SCALE = 0.25


# ---------------------------------------------------------------- features
def features(img):
    im = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(im, (3, 3), 0)
    lab = cv2.cvtColor(b, cv2.COLOR_BGR2Lab).astype(np.float32)
    ycc = cv2.cvtColor(b, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    hsv = cv2.cvtColor(b, cv2.COLOR_BGR2HSV).astype(np.float32)
    L = lab[..., 0]
    F = [lab[..., 0], lab[..., 1], lab[..., 2], ycc[..., 1], ycc[..., 2], hsv[..., 1],
         np.cos(hsv[..., 0] * np.pi / 90) * hsv[..., 1], np.sin(hsv[..., 0] * np.pi / 90) * hsv[..., 1]]
    for k in (5, 11, 21):                                   # texture + neighbourhood colour
        mu = cv2.blur(L, (k, k))
        F.append(np.sqrt(np.maximum(cv2.blur(L * L, (k, k)) - mu * mu, 0)))
        F.append(cv2.blur(lab[..., 1], (k, k)))
        F.append(cv2.blur(lab[..., 2], (k, k)))
    gm = np.hypot(cv2.Sobel(L, cv2.CV_32F, 1, 0), cv2.Sobel(L, cv2.CV_32F, 0, 1))
    for k in (7, 21):                                       # edge energy
        F.append(cv2.blur(gm, (k, k)))
    v = im.max(2) > 8
    for ch in (lab[..., 1], lab[..., 2], ycc[..., 1], ycc[..., 2], L):   # relative to the image (haze)
        F.append(ch - np.median(ch[v]))
    return np.stack(F, -1).astype(np.float32), v


HUE_SHIFT = 0   # set from --hue-shift in main()


def shift_hue(img, deg):
    """rotate every pixel's hue by deg (OpenCV units, 0-180) - e.g. orange Sun -> blue like the Earth."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + deg) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def load(split, f, mp):
    img = cv2.imread(f)
    if HUE_SHIFT:   # whole pipeline (forest + edges + ellipse pick) runs on the hue-rotated image
        img = shift_hue(img, HUE_SHIFT)
    F, v = features(img)
    gt = None
    if mp:
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (F.shape[1], F.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    return img, F, v, gt


def train(samples, a):
    rng = np.random.default_rng(a.seed)
    X, Y = [], []
    for F, v, gt in samples:
        idx = np.flatnonzero(v.ravel())
        pos, neg = idx[gt.ravel()[idx]], idx[~gt.ravel()[idx]]
        sel = np.concatenate([rng.choice(pos, min(a.pos_per_img, len(pos)), replace=False) if len(pos) else pos,
                              rng.choice(neg, min(a.neg_per_img, len(neg)), replace=False)])
        X.append(F.reshape(-1, F.shape[-1])[sel]); Y.append(gt.ravel()[sel])
    rf = RandomForestClassifier(a.trees, min_samples_leaf=5, n_jobs=-1, random_state=a.seed)
    return rf.fit(np.concatenate(X), np.concatenate(Y))


def predict(rf, F, v):
    p = rf.predict_proba(F.reshape(-1, F.shape[-1]))[:, 1].reshape(v.shape)
    p[~v] = 0
    return (p * 255).astype(np.uint8)


# ---------------------------------------------------------------- segmentation + output
def segment_and_save(img, prob8, split, name, mp, cg_args, ref, rng, out):
    h, w = img.shape[:2]
    CG.RF_PROB[0] = prob8
    e, method, det = CG.segment(img, cg_args, ref, rng)
    final = np.zeros((h, w), np.uint8)
    if e is not None:
        CG.draw_e(final, e, 255, -1)
    iou = None
    if mp:
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if gt.shape != final.shape:
            gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        gt = gt > 127; pr = final > 0
        iou = float((gt & pr).sum() / max((gt | pr).sum(), 1))
    for sub in ("masks", "panels", "prob"):
        os.makedirs(os.path.join(out, split, sub), exist_ok=True)
    cv2.imwrite(os.path.join(out, split, "masks", name + ".png"), final)
    cv2.imwrite(os.path.join(out, split, "prob", name + ".png"), cv2.resize(prob8, (w, h)))
    if det is not None:
        pan = CG.panel(img, det[6], det[5], det[4], e, final, method, iou, det[7])
    else:
        pan = CG.panel(img, np.zeros((h, w), np.uint8), None, None, None, final, method, iou, False)
    pan = pan.copy()
    cv2.rectangle(pan, (pan.shape[1] // 3, 0), (pan.shape[1] * 2 // 3, 22), (0, 0, 0), -1)
    cv2.putText(pan, "RF prob>thr (green) / blob (cyan) / Canny (red)", (pan.shape[1] // 3 + 5, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(out, split, "panels", name + ".jpg"), pan, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{split:7s} {name:20s} {method:28s}" + ("" if iou is None else f" IoU={iou:.3f}"), flush=True)
    return dict(split=split, image=name, method=method, iou="" if iou is None else round(iou, 4))


# ================================================================ v2: TWO-STAGE FOREST + LEARNED ELLIPSE PICK
# stage 1: the forest above (colour + texture features) -> probability map p1
# stage 2: a second forest that sees the same features PLUS context from p1 (p1 smoothed at 3 scales, local max,
#          normalised p1, distance to the centre of the confident region, size of that region). It learns e.g.
#          "medium probability far from the main blob = background", which cleans halos and fills cloudy gaps.
# pick:    every candidate ellipse (thresholds 0.3-0.85 x blob / convex hull x blob fit / Canny+RANSAC fit) is
#          described by 23 numbers (soft IoU, rim edge coverage, colour contrast, mean probability inside / just
#          outside, size, aspect, ...); an extra-trees regressor trained on Dataset_25 predicts each candidate's IoU
#          with the true mask, and the highest prediction wins.
V2_THRS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.85]


def context(p, v):
    """context features from a stage-1 probability map (1/4 resolution)."""
    p = p.astype(np.float32)
    C = [p]
    for k in (5, 15, 41):
        C.append(cv2.blur(p, (k, k)))
    C.append(cv2.dilate(p, np.ones((15, 15), np.uint8)))
    C.append(p - C[3])
    q = np.clip(p / max(np.percentile(p[v], 99.5), 1e-3), 0, 1) if v.any() else p
    C.append(q)
    w2 = q ** 2 * v
    h, w = p.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sw = w2.sum() + 1e-6
    cx, cy = (w2 * xx).sum() / sw, (w2 * yy).sum() / sw
    r = np.sqrt(max((q > 0.5).sum(), 1) / np.pi)
    C.append(np.hypot(xx - cx, yy - cy) / r)
    C.append(np.full_like(p, (q > 0.5).mean()))
    return np.stack(C, -1)


def proba(rf, X, v):
    p = rf.predict_proba(X.reshape(-1, X.shape[-1]))[:, 1].reshape(v.shape)
    p[~v] = 0
    return p


def fit_forest(Xs, ys, a):
    rf = RandomForestClassifier(a.trees, min_samples_leaf=5, n_jobs=-1, random_state=a.seed)
    return rf.fit(np.concatenate(Xs), np.concatenate(ys))


def sample_idx(v, gt, a, rng):
    idx = np.flatnonzero(v.ravel())
    g = gt.ravel()[idx]
    pos, neg = idx[g], idx[~g]
    return np.concatenate([rng.choice(pos, min(a.pos_per_img, len(pos)), replace=False) if len(pos) else pos,
                           rng.choice(neg, min(a.neg_per_img, len(neg)), replace=False)])


def candidate_pool(img, prob8, a):
    """all candidate ellipses for one image + 23 descriptive numbers each."""
    ca = CG.args_(["--data", ".", "--out", ".", "--spaces", "rf", "--rf-thrs", *map(str, V2_THRS),
                   "--max-aspect", str(a.max_aspect), "--soft-gamma", "2"])
    ca.blur |= 1
    CG.RF_PROB[0] = prob8
    ref = CG.REFS["earth"][1:]
    rng = np.random.default_rng(a.seed)
    h, w = img.shape[:2]
    valid = valid_mask(img); bz = border_zone(valid)
    vv = cv2.resize(valid.astype(np.uint8), (prob8.shape[1], prob8.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    pv = prob8[vv].astype(np.float32) / 255
    core = (pv > 0.85).sum() / max((pv > 0.5).sum(), 1)
    pool, base = [], None
    for thr in V2_THRS:
        ca.rf_thr = thr
        m, prob, blur, _ = colour_mask(img, valid, ca, ref, "rf")
        if base is None:
            base = (prob, blur)
        for rank, (s, b, be) in enumerate(pick_blob(m, prob, valid, bz, ca)):
            r = fit(b, be, blur, valid, bz, ca, rng)
            if r[1] == "ransac_ellipse":
                pool.append((r[0], thr, 1, 0, rank, r[2]))
            pool.append((be, thr, 0, 0, rank, r[2] if r[1] == "ransac_ellipse" else 0))
        hc = hull_candidate(m, valid, bz, ca)
        if hc is not None:
            r = fit(hc[0], hc[1], blur, valid, bz, ca, rng)
            if r[1] == "ransac_ellipse":
                pool.append((r[0], thr, 1, 1, 0, r[2]))
            pool.append((hc[1], thr, 0, 1, 0, r[2] if r[1] == "ransac_ellipse" else 0))
    prob, blur = base
    vs = cv2.resize(valid.astype(np.uint8), (w // 4, h // 4), interpolation=cv2.INTER_NEAREST) > 0
    ps0 = cv2.resize(prob, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    ps = np.clip(ps0 / max(np.percentile(ps0[vs], 99.5), 1e-3), 0, 1)
    cache, out = {}, []
    for e, thr, ransac, hull, rank, sup in pool:
        if e is None or not np.all(np.isfinite(e[0])) or not np.all(np.isfinite(e[1])):
            continue
        si1 = soft_iou(ps, vs, e, (h, w)); si2 = soft_iou(ps ** 2, vs, e, (h, w))
        sc, cov, _ = select_score(e, img, blur, valid, bz, cache)
        Em = np.zeros((h // 4, w // 4), np.uint8)
        (cx, cy), (A, B), ang = e
        cv2.ellipse(Em, (int(cx / 4), int(cy / 4)), (max(1, int(A / 8)), max(1, int(B / 8))), float(ang), 0, 360, 1, -1)
        Em = Em.astype(bool); Ev = Em & vs
        pin = float(ps0[Ev].mean()) if Ev.any() else 0.0
        pout = float(ps0[vs & ~Ev].mean()) if (vs & ~Ev).any() else 0.0
        ring = cv2.dilate(Em.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & ~Em & vs
        pring = float(ps0[ring].mean()) if ring.any() else 0.0
        f = [thr, ransac, hull, rank, sup, si1, si2, sc, cov, Ev.sum() / max(vs.sum(), 1),
             Ev.sum() / max(np.pi * A * B / 64, 1), max(A, B) / max(min(A, B), 1), pin, pout, pring, pin - pring,
             core, max(A, B) / max(h, w)]
        out.append((e, f))
    if not out:
        return [], np.zeros((0, 23), np.float32)
    X = np.array([f for _, f in out], np.float32)
    rel = [X[:, c] - X[:, c].max() for c in (5, 6, 7, 8, 15)]      # each candidate relative to the image's best
    return [e for e, _ in out], np.column_stack([X] + rel).astype(np.float32)


def _pool_job(job):
    f, prob8, shift, a = job
    img = cv2.imread(f)
    if shift:
        img = shift_hue(img, shift)
    return candidate_pool(img, prob8, a)


def ellipse_iou(e, gt):
    m = np.zeros(gt.shape, np.uint8)
    if e is not None:
        CG.draw_e(m, e, 255, -1)
    m = m > 0
    return float((m & gt).sum() / max((m | gt).sum(), 1))


def train_v2(data, idx, a, log=print):
    """data[i] = (file, F, v, gt_small, gt_full_path). Trains stage 1, stage 2 and the ellipse ranker on images idx.
    Out-of-fold maps (inner k-fold) are used wherever a later stage learns from an earlier one, so it learns
    from maps that look like the ones it will see on new images."""
    from multiprocessing import Pool
    from sklearn.ensemble import ExtraTreesRegressor
    rng = np.random.default_rng(a.seed)
    idx = list(idx)
    S1 = {i: sample_idx(data[i][2], data[i][3], a, rng) for i in idx}
    fr = np.array([frame_id(os.path.splitext(os.path.basename(data[i][0]))[0]) for i in idx])
    uf = np.unique(fr); np.random.default_rng(a.seed + 1).shuffle(uf)
    inner = np.array([{x: j % a.inner_folds for j, x in enumerate(uf)}[x] for x in fr])
    X1 = lambda i: data[i][1]
    def forest(ids, X):
        return fit_forest([X(i).reshape(-1, X(i).shape[-1])[S1[i]].astype(np.float32) for i in ids],
                          [data[i][3].ravel()[S1[i]] for i in ids], a)
    # 1. out-of-fold stage-1 maps
    P1 = {}
    for j in range(a.inner_folds):
        tr = [i for i, g in zip(idx, inner) if g != j]
        rf = forest(tr, X1)
        for i, g in zip(idx, inner):
            if g == j:
                P1[i] = proba(rf, data[i][1].astype(np.float32), data[i][2])
        log(f"   stage 1, inner fold {j + 1}/{a.inner_folds}")
    X2 = lambda i: np.concatenate([data[i][1].astype(np.float32), context(P1[i], data[i][2])], -1)
    # 2. out-of-fold stage-2 maps (for the ranker)
    P2 = {}
    for j in range(a.inner_folds):
        tr = [i for i, g in zip(idx, inner) if g != j]
        rf = forest(tr, X2)
        for i, g in zip(idx, inner):
            if g == j:
                P2[i] = proba(rf, X2(i), data[i][2])
        log(f"   stage 2, inner fold {j + 1}/{a.inner_folds}")
    # 3. ranker: candidate ellipses from the out-of-fold stage-2 maps, target = their true IoU
    jobs = []
    for i in idx:
        img_shape = (data[i][4][1], data[i][4][2])
        p8 = cv2.resize((P2[i] * 255).astype(np.uint8), (img_shape[1], img_shape[0]))
        jobs.append((data[i][0], p8, HUE_SHIFT, a))
    with Pool(a.workers) as pool:
        pools = pool.map(_pool_job, jobs, chunksize=1)
    Xr, yr = [], []
    for i, (ells, X) in zip(idx, pools):
        if not ells:
            continue
        gt = cv2.imread(data[i][4][0], cv2.IMREAD_GRAYSCALE)
        gt = cv2.resize(gt, (data[i][4][2], data[i][4][1]), interpolation=cv2.INTER_NEAREST) > 127
        Xr.append(X); yr.append([ellipse_iou(e, gt) for e in ells])
    ranker = ExtraTreesRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=a.seed).fit(np.vstack(Xr), np.concatenate(yr))
    log("   ellipse ranker trained")
    # 4. final forests on all training images
    rf1 = forest(idx, X1)
    rf2 = forest(idx, X2)
    log("   final stage-1 and stage-2 forests trained")
    return {"version": 2, "rf1": rf1, "rf2": rf2, "ranker": ranker}


def predict_v2(model, F, v):
    p1 = proba(model["rf1"], F.astype(np.float32), v)
    p2 = proba(model["rf2"], np.concatenate([F.astype(np.float32), context(p1, v)], -1), v)
    return (p2 * 255).astype(np.uint8)


def segment_and_save_v2(img, prob8, split, name, mp, model, a, cg_args, ref, rng, out, pre=None):
    h, w = img.shape[:2]
    p_full = cv2.resize(prob8, (w, h))
    ells, X = pre if pre is not None else candidate_pool(img, p_full, a)
    if ells:
        e = ells[int(np.argmax(model["ranker"].predict(X)))]
        method = "v2: learned pick"
    else:                                   # nothing found: plain pick
        CG.RF_PROB[0] = p_full
        e, method, _ = CG.segment(img, cg_args, ref, rng)
        method = "v2: fallback " + method
    final = np.zeros((h, w), np.uint8)
    if e is not None:
        CG.draw_e(final, e, 255, -1)
    iou = None
    if mp:
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if gt.shape != final.shape:
            gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
        gt = gt > 127; pr = final > 0
        iou = float((gt & pr).sum() / max((gt | pr).sum(), 1))
    for sub in ("masks", "panels", "prob"):
        os.makedirs(os.path.join(out, split, sub), exist_ok=True)
    cv2.imwrite(os.path.join(out, split, "masks", name + ".png"), final)
    cv2.imwrite(os.path.join(out, split, "prob", name + ".png"), p_full)
    pan = CG.panel(img, ((p_full > 127) * 255).astype(np.uint8), None, None, e, final, method, iou, False).copy()
    cv2.rectangle(pan, (pan.shape[1] // 3, 0), (pan.shape[1] * 2 // 3, 22), (0, 0, 0), -1)
    cv2.putText(pan, "stage-2 forest prob > 0.5 (green)", (pan.shape[1] // 3 + 5, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imwrite(os.path.join(out, split, "panels", name + ".jpg"), pan, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{split:7s} {name:20s} {method:28s}" + ("" if iou is None else f" IoU={iou:.3f}"), flush=True)
    return dict(split=split, image=name, method=method, iou="" if iou is None else round(iou, 4))


def load_v2(items):
    """features of every image, kept in memory as float16: (file, F, v, gt_small, (mask_path, h, w))."""
    data = []
    for split, f, mp in items:
        img, F, v, gt = load(split, f, mp)
        data.append((f, F.astype(np.float16), v, gt, (mp, img.shape[0], img.shape[1])))
    return data


def write_metrics(rows, out):
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metrics.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    scored = [r for r in rows if r["iou"] != ""]
    if scored:
        lines = []
        for s in sorted({r["split"] for r in scored}) + ["ALL"]:
            v = [r["iou"] for r in scored if s == "ALL" or r["split"] == s]
            lines.append(f"{s:7s} n={len(v):3d}  mean IoU={np.mean(v):.3f}")
        open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


def frame_id(name):
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else hash(name)


# ================================================================ INTERACTIVE VIEWER
VIEW_HELP = """keys:  d / right / space = next    a / left = previous    trackbar = jump
       m = view mode (overlay / side by side / mask only)    g = show/hide GT outline
       o = order by IoU (worst first) / by name              s = save this view as PNG
       q / Esc = quit"""
RIGHT_KEYS = {ord("d"), ord(" "), 2555904, 65363, 63235, 83}
LEFT_KEYS = {ord("a"), 2424832, 65361, 63234, 81}


def view(out, data, start_worst=False, headless_test=None):
    """Browse saved masks over their images. Predicted mask = red fill + yellow outline,
    GT (if present) = green outline. IoU shown when GT exists."""
    items = []
    for split, f, mp in collect(data):
        name = os.path.splitext(os.path.basename(f))[0]
        mk = os.path.join(out, split, "masks", name + ".png")
        if os.path.exists(mk):
            items.append((split, name, f, mk, mp))
    if not items:
        sys.exit(f"no saved masks found under {out}/<split>/masks for the images in {data}")
    iou_cache = {}

    def get_iou(k):
        if k not in iou_cache:
            _, _, f, mk, mp = items[k]
            if not mp:
                iou_cache[k] = None
            else:
                pr = cv2.imread(mk, cv2.IMREAD_GRAYSCALE) > 127
                gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                gt = cv2.resize(gt, pr.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
                iou_cache[k] = float((pr & gt).sum() / max((pr | gt).sum(), 1))
        return iou_cache[k]

    order = list(range(len(items)))
    by_iou = False
    if start_worst:
        order = sorted(order, key=lambda k: (get_iou(k) if get_iou(k) is not None else 2.0)); by_iou = True
    state = dict(i=0, mode=0, gt=True)
    win = "AO masks  (h = print keys in terminal)"

    def render():
        k = order[state["i"]]
        split, name, f, mk, mp = items[k]
        img = cv2.imread(f)
        pr = cv2.imread(mk, cv2.IMREAD_GRAYSCALE)
        pr = cv2.resize(pr, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        gt = None
        if mp:
            gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        cp = cv2.findContours(pr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        cg = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0] if gt is not None else []
        if state["mode"] == 0:                      # overlay
            v = img.copy()
            v[pr] = (0.55 * v[pr] + (0, 0, 115)).astype(np.uint8)
            cv2.drawContours(v, cp, -1, (0, 255, 255), 3)
            if state["gt"]:
                cv2.drawContours(v, cg, -1, (0, 255, 0), 2)
        elif state["mode"] == 1:                    # side by side
            pm = cv2.cvtColor(pr.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            tiles = [img, pm]
            if gt is not None and state["gt"]:
                tiles.append(cv2.cvtColor(gt.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
            v = np.hstack(tiles)
        else:                                       # mask only
            v = cv2.cvtColor(pr.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
            if state["gt"]:
                cv2.drawContours(v, cg, -1, (0, 255, 0), 2)
        s = 1400 / v.shape[1] if v.shape[1] > 1400 else 1.0
        if s != 1.0:
            v = cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        iou = get_iou(k)
        txt = f"{state['i'] + 1}/{len(order)}  {split}/{name}" + (f"   IoU {iou:.3f}" if iou is not None else "") + \
              ("   [worst first]" if by_iou else "") + ["   overlay", "   side by side", "   mask only"][state["mode"]]
        bar = np.zeros((34, v.shape[1], 3), np.uint8)
        cv2.putText(bar, txt, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        return np.vstack([bar, v]), (split, name)

    if headless_test:                               # for testing without a display: write the first views
        for st in ({"mode": 0}, {"mode": 1}, {"mode": 2}):
            state.update(st); v, _ = render()
            cv2.imwrite(headless_test.replace(".png", f"_mode{st['mode']}.png"), v)
        return

    print(VIEW_HELP)
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    def on_bar(x):
        state["i"] = min(max(x, 0), len(order) - 1)
    if len(order) > 1:
        cv2.createTrackbar("frame", win, 0, len(order) - 1, on_bar)
    while True:
        v, (split, name) = render()
        cv2.imshow(win, v)
        key = cv2.waitKeyEx(50)
        if key == -1:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        k8 = key & 0xFF
        if key in RIGHT_KEYS or k8 in (ord("d"), ord(" ")):
            state["i"] = (state["i"] + 1) % len(order)
        elif key in LEFT_KEYS or k8 == ord("a"):
            state["i"] = (state["i"] - 1) % len(order)
        elif k8 == ord("m"):
            state["mode"] = (state["mode"] + 1) % 3
        elif k8 == ord("g"):
            state["gt"] = not state["gt"]
        elif k8 == ord("o"):
            by_iou = not by_iou
            order[:] = sorted(range(len(items)), key=lambda k: (get_iou(k) if get_iou(k) is not None else 2.0)) \
                if by_iou else list(range(len(items)))
            state["i"] = 0
        elif k8 == ord("s"):
            d = os.path.join(out, "screenshots"); os.makedirs(d, exist_ok=True)
            fn = os.path.join(d, f"{split}_{name}_mode{state['mode']}.png"); cv2.imwrite(fn, v); print("saved", fn)
        elif k8 == ord("h"):
            print(VIEW_HELP)
        elif k8 in (ord("q"), 27):
            break
        if len(order) > 1:
            cv2.setTrackbarPos("frame", win, state["i"])
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["cv", "train", "segment", "view"])
    p.add_argument("--show", action="store_true", help="cv / segment: open the interactive viewer when done")
    p.add_argument("--worst-first", action="store_true", help="viewer: start with the lowest-IoU images")
    p.add_argument("--headless-test", default=None, help=argparse.SUPPRESS)
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="results_rf")
    p.add_argument("--model", default="ao_rf.joblib")
    p.add_argument("--ao", choices=["earth", "sun"], default="earth")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--trees", type=int, default=150)
    p.add_argument("--pos-per-img", type=int, default=800)
    p.add_argument("--neg-per-img", type=int, default=1200)
    p.add_argument("--rf-thrs", type=float, nargs="+", default=[0.5, 0.7, 0.85],
                   help="probability thresholds; each gives blob candidates")
    p.add_argument("--max-aspect", type=float, default=4.0, help="longest/shortest axis allowed (AO seen at a steep angle)")
    p.add_argument("--soft-gamma", type=float, default=2.0,
                   help="final pick: soft IoU between the ellipse and probability^gamma (2 = trust confident pixels)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pipeline", choices=["auto", "v1", "v2"], default="auto",
                   help="segment with a v2 model: v2 = two-stage forest + learned pick; v1 = first forest + hand-tuned pick. "
                        "auto = v2 for the Earth, v1 for --ao sun (v2 learned Earth scenes; on the Sun photo v1 is better)")
    p.add_argument("--legacy", action="store_true", help="train / cv the older single-forest version (v1) instead of v2")
    p.add_argument("--inner-folds", type=int, default=5, help="v2: inner folds for the out-of-fold maps")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2, help="v2: processes for the candidate ellipses")
    p.add_argument("--hue-shift", type=int, default=None,
                   help="rotate image hue before the forest sees it (OpenCV units 0-180). Default: 0 for --ao earth, "
                        "85 for --ao sun, which turns the orange Sun blue so the EARTH model can be used on it")
    a = p.parse_args()
    global HUE_SHIFT
    HUE_SHIFT = a.hue_shift if a.hue_shift is not None else (85 if a.ao == "sun" else 0)
    if HUE_SHIFT:
        print(f"hue shift {HUE_SHIFT} applied before the forest", flush=True)

    cg_args = CG.args_(["--data", a.data, "--out", a.out, "--ao", "earth" if HUE_SHIFT else a.ao, "--spaces", "rf",
                        "--rf-thrs", *map(str, a.rf_thrs), "--max-aspect", str(a.max_aspect),
                        "--soft-gamma", str(a.soft_gamma), "--seed", str(a.seed)])
    cg_args.blur |= 1
    ref = CG.REFS["earth" if HUE_SHIFT else a.ao][1:]   # after a hue shift the AO looks Earth-coloured
    rng = np.random.default_rng(a.seed)
    items = CG.collect(a.data)
    if not items:
        where = os.path.abspath(a.data)
        sys.exit(f"no images found in {where}\n"
                 + ("  (that folder does not exist - put the path of YOUR image folder after --data)" if not os.path.isdir(where)
                    else "  (expected .png/.jpg/.bmp/.tif files in it, in an images/ subfolder, or in Easy/Medium/Hard)"))

    if a.mode == "view":
        view(a.out, a.data, a.worst_first, a.headless_test)
        return

    if a.mode == "train":
        import joblib
        items = [it for it in items if it[2]]
        print(f"training on {len(items)} images with masks" + (" (v1, single forest)" if a.legacy else " (v2)"), flush=True)
        if a.legacy:
            model = train([load(*it)[1:] for it in items], a)
        else:
            model = train_v2(load_v2(items), range(len(items)), a, log=lambda m: print(m, flush=True))
        joblib.dump(model, a.model, compress=3)
        print(f"saved {a.model}")
        return

    if a.mode == "segment":
        import joblib
        rf = joblib.load(a.model)
        v2 = isinstance(rf, dict) and rf.get("version") == 2       # older model files still work (v1 pipeline)
        if v2 and (a.pipeline == "v1" or (a.pipeline == "auto" and a.ao == "sun")):
            rf, v2 = rf["rf1"], False                              # stage-1 forest + hand-tuned pick
        print("pipeline:", "v2 (two-stage forest + learned ellipse pick)" if v2 else "v1 (single forest + hand-tuned pick)", flush=True)
        rows = []
        for split, f, mp in items:
            img, F, v, _ = load(split, f, mp)
            name = os.path.splitext(os.path.basename(f))[0]
            if v2:
                rows.append(segment_and_save_v2(img, predict_v2(rf, F, v), split, name, mp, rf, a, cg_args, ref, rng, a.out))
            else:
                rows.append(segment_and_save(img, predict(rf, F, v), split, name, mp, cg_args, ref, rng, a.out))
        write_metrics(rows, a.out)
        if a.show:
            view(a.out, a.data, a.worst_first)
        return

    # cv: grouped by frame number, so every version of a frame (Easy/Medium/Hard) is held out together
    items = [it for it in items if it[2]]
    frames = np.array([frame_id(os.path.splitext(os.path.basename(f))[0]) for _, f, _ in items])
    uf = np.unique(frames); np.random.default_rng(a.seed).shuffle(uf)
    fold_of = {fr: i % a.folds for i, fr in enumerate(uf)}
    print(f"cv: {len(items)} images, {len(uf)} distinct frames, {a.folds} folds" + (" (v1)" if a.legacy else " (v2)"), flush=True)
    if not a.legacy:
        data = load_v2(items)
        rows = []
        for k in range(a.folds):
            tr = [i for i in range(len(items)) if fold_of[frames[i]] != k]
            print(f"-- fold {k + 1}/{a.folds}: training on {len(tr)} images", flush=True)
            model = train_v2(data, tr, a, log=lambda m: print(m, flush=True))
            from multiprocessing import Pool
            te = [i for i in range(len(items)) if fold_of[frames[i]] == k]
            P = {i: predict_v2(model, data[i][1], data[i][2]) for i in te}
            with Pool(a.workers) as pool:          # candidate ellipses in parallel
                pres = pool.map(_pool_job, [(items[i][1], cv2.resize(P[i], (data[i][4][2], data[i][4][1])), HUE_SHIFT, a)
                                            for i in te], chunksize=1)
            for i, pre in zip(te, pres):
                split, f, mp = items[i]
                img = cv2.imread(f)
                if HUE_SHIFT:
                    img = shift_hue(img, HUE_SHIFT)
                name = os.path.splitext(os.path.basename(f))[0]
                rows.append(segment_and_save_v2(img, P[i], split, name, mp, model, a, cg_args, ref, rng, a.out, pre=pre))
            print(f"-- fold {k + 1}/{a.folds} done", flush=True)
        write_metrics(rows, a.out)
        if a.show:
            view(a.out, a.data, a.worst_first)
        return
    cache = [load(*it) for it in items]
    rows = []
    for k in range(a.folds):
        tr = [cache[i][1:] for i in range(len(items)) if fold_of[frames[i]] != k]
        rf = train(tr, a)
        for i, (split, f, mp) in enumerate(items):
            if fold_of[frames[i]] != k:
                continue
            img, F, v, _ = cache[i]
            name = os.path.splitext(os.path.basename(f))[0]
            rows.append(segment_and_save(img, predict(rf, F, v), split, name, mp, cg_args, ref, rng, a.out))
        print(f"-- fold {k + 1}/{a.folds} done", flush=True)
    write_metrics(rows, a.out)
    if a.show:
        view(a.out, a.data, a.worst_first)


if __name__ == "__main__":
    main()
