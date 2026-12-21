#!/usr/bin/env python3
"""
Task 1a, Method 2: three colour spaces + Otsu + Canny/RANSAC ellipse + selector.

Pipeline per image
  1. Gaussian blur. The image is converted to YCrCb, Lab and HSV.
  2. In each colour space, a colour score (closeness to the AO reference colour) is thresholded with Otsu,
     and the resulting blobs (plus a convex-hull candidate for cloudy Earths) become candidates.
  3. For each candidate: Canny edges near its outline, RANSAC ellipse fit, or an ellipse fitted to the
     blob's free outline (outline on the image border / black padding is ignored, so cut-off AOs work).
  4. Selector: the final ellipse is the candidate with the best
        rim Canny coverage x inside/outside colour contrast x (area / max area)^0.5.
     Hazy frames keep the contrast-stretched YCrCb result.
  5. Final mask = the filled ellipse, clipped to the image.

Usage
  python method2_colour_spaces.py --data Dataset_25 --out results_m2 --ao earth
  python method2_colour_spaces.py --data sun_photos --out results_m2_sun --ao sun
--data may be Dataset_25 (Easy/Medium/Hard/{images,masks}), one split folder, or a plain image folder.
Outputs: <out>/<split>/masks/*.png, <out>/<split>/panels/*.jpg, metrics.csv (IoU if GT masks exist).
"""
import argparse, csv, glob, os, sys
import cv2
import numpy as np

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
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    def files(d): return sorted(f for e in exts for f in glob.glob(os.path.join(d, e)))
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


def main():
    a = args_(); a.blur |= 1
    a.spaces = a.spaces or [a.space]
    ref = tuple(a.ref_crcb) if a.ref_crcb else REFS[a.ao][1:]
    items = collect(a.data)
    if not items:
        sys.exit(f"no images found in {a.data}")
    rng = np.random.default_rng(a.seed)
    rows = []
    for split, f, mp in items:
        img = cv2.imread(f)
        name = os.path.splitext(os.path.basename(f))[0]
        h, w = img.shape[:2]
        if a.rf_dir:
            RF_PROB[0] = cv2.imread(os.path.join(a.rf_dir, split, name + ".png"), cv2.IMREAD_GRAYSCALE)
        e, method, det = segment(img, a, ref, rng)
        final = np.zeros((h, w), np.uint8)
        if e is not None:
            draw_e(final, e, 255, -1)          # clipped to the image automatically
        iou = None
        if mp:
            gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if gt.shape != final.shape:
                gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST)
            gt = gt > 127; pr = final > 0
            iou = (gt & pr).sum() / max((gt | pr).sum(), 1)
        for sub in ("masks", "panels"):
            os.makedirs(os.path.join(a.out, split, sub), exist_ok=True)
        cv2.imwrite(os.path.join(a.out, split, "masks", name + ".png"), final)
        if det is not None:
            pan = panel(img, det[6], det[5], det[4], e, final, method, iou, det[7])
        else:
            pan = panel(img, np.zeros((h, w), np.uint8), None, None, None, final, method, iou, False)
        cv2.imwrite(os.path.join(a.out, split, "panels", name + ".jpg"), pan, [cv2.IMWRITE_JPEG_QUALITY, 85])
        rows.append(dict(split=split, image=name, method=method,
                         edge_support=round(det[3], 3) if det is not None else 0,
                         haze_stretch=int(det[7]) if det is not None else 0,
                         iou="" if iou is None else round(float(iou), 4)))
        print(f"{split:7s} {name:20s} {method:28s}" + ("" if iou is None else f" IoU={iou:.3f}"), flush=True)
    with open(os.path.join(a.out, "metrics.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    scored = [r for r in rows if r["iou"] != ""]
    if scored:
        lines = []
        for s in sorted({r["split"] for r in scored}) + ["ALL"]:
            v = [r["iou"] for r in scored if s == "ALL" or r["split"] == s]
            lines.append(f"{s:7s} n={len(v):3d}  mean IoU={np.mean(v):.3f}")
        open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
    print(f"masks + panels in {a.out}/<split>/")


if __name__ == "__main__":
    main()
