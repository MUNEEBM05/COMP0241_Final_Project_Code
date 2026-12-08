"""Robust astronomical-object (AO) segmentation: colour-agnostic, handles objects
that are cut by the frame, off-centre, tilted/elliptical, and cluttered backgrounds.

Public API (each returns a uint8 mask, 0/255, same size as the input image):
    method_colour(img, offset=0.0)                 appearance: auto channel + Otsu
    method_geometry(img, scale=1.0, edge_pct=92)   shape: RANSAC arc fit (circle/ellipse)
    method_combined(img, offset=0.0, band=0.12)    fusion of both
"""
import cv2
import numpy as np

MAXD = 480  # all analysis is done at this max side length, then scaled back up


# ----------------------------------------------------------------- utilities
def _small(img):
    s = min(1.0, MAXD / max(img.shape[:2]))
    if s < 1:
        return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s
    return img.copy(), 1.0

def _largest_cc(m):
    n, lab, st, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), 8)
    if n <= 1:
        return np.zeros_like(m, np.uint8)
    k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
    return ((lab == k) * 255).astype(np.uint8)

def _fill_holes(m):
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 255, -1)
    return out

def _clean(m, k=5):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return _fill_holes(_largest_cc(m))

def _border_band(shape, w=3):
    b = np.zeros(shape, bool)
    b[:w] = b[-w:] = True
    b[:, :w] = b[:, -w:] = True
    return b

def _iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0

def _up(mask_small, shape):
    m = cv2.resize(mask_small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return ((m > 127) * 255).astype(np.uint8)


# ------------------------------------------------- Method A: appearance (colour)
def _channels(small):
    sm = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)
    # distance of every pixel from the median colour of the frame border
    bb = _border_band(small.shape[:2], 4)
    bg = np.median(lab[bb].astype(np.float32), axis=0)
    dist = np.linalg.norm(lab.astype(np.float32) - bg, axis=2)
    dist = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return {"L": lab[..., 0], "a": lab[..., 1], "b": lab[..., 2],
            "S": hsv[..., 1], "V": hsv[..., 2], "dist": dist}

def _colour_candidates(small, offset=0.0, top=3):
    """Auto-select the best-separating channels (Otsu), threshold, return both
    polarities as candidate masks. `offset` shifts the threshold in std-dev units."""
    scored = []
    for name, ch in _channels(small).items():
        t, _ = cv2.threshold(ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        hi = ch > t
        if hi.all() or (~hi).all():
            continue
        m1, m0 = ch[hi].mean(), ch[~hi].mean()
        w1 = hi.mean()
        eta = w1 * (1 - w1) * (m1 - m0) ** 2 / (ch.astype(np.float32).var() + 1e-6)
        scored.append((eta, name, ch, t))
    scored.sort(key=lambda x: -x[0])
    cands = []
    for eta, name, ch, t in scored[:top]:
        te = t + offset * ch.std()
        for pol in (True, False):
            m = (ch > te) if pol else (ch <= te)
            m = _clean((m * 255).astype(np.uint8))
            if m.any():
                cands.append((name, m))
    return cands

def _blob_score(m):
    """Prefer compact, convex blobs that are not the frame-filling background."""
    a = (m > 0).sum()
    if a < 0.01 * m.size or a > 0.9 * m.size:
        return -1.0
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
    solidity = a / max(hull, 1)
    border = (m[_border_band(m.shape)] > 0).mean()
    return solidity - 0.4 * border

def method_colour(img, offset=0.0):
    """Colour-agnostic thresholding. Picks the most separable channel, then takes as
    object the polarity that touches the frame border least."""
    small, _ = _small(img)
    cands = _colour_candidates(small, offset, top=3)
    if not cands:
        return np.zeros(img.shape[:2], np.uint8)
    best = max(cands, key=lambda c: _blob_score(c[1]))
    return _up(best[1], img.shape[:2])


# ------------------------------------------- Method B: geometry (arc-based fit)
def _edge_points(small, edge_pct=92):
    p = float(np.percentile(small, 99.5))
    norm = np.clip(small.astype(np.float32) * (255.0 / max(p, 8.0)), 0, 255)   # exposure-invariant
    g = cv2.GaussianBlur(norm, (5, 5), 1.2)
    gx = np.stack([cv2.Sobel(g[..., c], cv2.CV_32F, 1, 0, ksize=3) for c in range(3)], -1)
    gy = np.stack([cv2.Sobel(g[..., c], cv2.CV_32F, 0, 1, ksize=3) for c in range(3)], -1)
    mag3 = np.hypot(gx, gy)
    k = mag3.argmax(-1)
    ii = np.indices(k.shape)
    GX, GY, M = gx[ii[0], ii[1], k], gy[ii[0], ii[1], k], mag3.max(-1)
    hi = np.percentile(M, edge_pct)
    lo = 0.4 * hi
    g8 = cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(g8, max(1, lo / 4), max(2, hi / 4))            # Canny uses a 1/4-scaled gradient
    e[M < lo] = 0
    e[_border_band(e.shape, 5)] = 0              # ignore the frame itself (partial AOs!)
    ys, xs = np.nonzero(e)
    mg = M[ys, xs] + 1e-6
    return xs.astype(np.float32), ys.astype(np.float32), GX[ys, xs] / mg, GY[ys, xs] / mg

def _support(xs, ys, nx, ny, cx, cy, r, tol):
    """Inliers of circle (cx,cy,r): on the circle AND edge normal radial AND the contrast
    polarity consistent all around (bright->dark the same way). Returns best-polarity mask."""
    dx = xs - cx; dy = ys - cy
    d = np.hypot(dx, dy) + 1e-6
    rs = (dx * nx + dy * ny) / d                    # signed radial alignment
    on = np.abs(d - r) < max(2.0, tol * r)
    pos, neg = on & (rs > 0.85), on & (rs < -0.85)
    return pos if pos.sum() >= neg.sum() else neg

def _circle_lsq(x, y):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0], sol[1]
    return cx, cy, float(np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 1e-6)))

def _ransac_circle(xs, ys, nx, ny, shape, iters=6000, tol=0.04, seed=0):
    """1-point RANSAC from edge normals (centre = p -/+ r*n): handles centres outside the
    frame, i.e. partial objects. Uses polarity-consistent support + arc-span check."""
    N = len(xs)
    if N < 40:
        return None
    if N > 8000:                                    # subsample for speed
        k = np.random.default_rng(seed).choice(N, 8000, replace=False)
        xs, ys, nx, ny = xs[k], ys[k], nx[k], ny[k]; N = 8000
    rng = np.random.default_rng(seed)
    H, W = shape
    rmin, rmax = 0.08 * min(H, W), 1.6 * max(H, W)
    idx = rng.integers(0, N, iters)
    r = np.exp(rng.uniform(np.log(rmin), np.log(rmax), iters)).astype(np.float32)
    sgn = rng.choice([-1.0, 1.0], iters).astype(np.float32)
    cx = xs[idx] + sgn * r * nx[idx]
    cy = ys[idx] + sgn * r * ny[idx]
    cnt = np.zeros(iters, np.int32)
    for s0 in range(0, iters, 100):
        sl = slice(s0, s0 + 100)
        dx = xs[None] - cx[sl, None]; dy = ys[None] - cy[sl, None]
        d = np.hypot(dx, dy) + 1e-6
        rs = (dx * nx[None] + dy * ny[None]) / d
        on = np.abs(d - r[sl, None]) < np.maximum(2.0, tol * r[sl, None])
        cnt[sl] = np.maximum((on & (rs > 0.85)).sum(1), (on & (rs < -0.85)).sum(1))
    found = []
    for j in np.argsort(-cnt)[:30]:
        c0x, c0y, r0 = float(cx[j]), float(cy[j]), float(r[j])
        for _ in range(3):                          # least-squares refinement
            inl = _support(xs, ys, nx, ny, c0x, c0y, r0, tol * 1.5)
            if inl.sum() < 20: break
            c0x, c0y, r0 = _circle_lsq(xs[inl], ys[inl])
            if not (rmin * 0.5 < r0 < rmax * 1.2): break
        inl = _support(xs, ys, nx, ny, c0x, c0y, r0, tol)
        if inl.sum() < 25 or not (rmin * 0.5 < r0 < rmax * 1.2):
            continue
        ang = np.arctan2(ys[inl] - c0y, xs[inl] - c0x)
        bins = len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12))
        if bins < 3:
            continue
        score = inl.sum() * min(1.0, bins / 6) / (1 + 0.5 * max(0.0, r0 / max(H, W) - 0.8))
        found.append((score, (c0x, c0y, r0, int(inl.sum()), bins)))
    if not found:
        return None
    best_score, best = max(found, key=lambda f: f[0])
    for sc, c in found:                      # prefer the outermost concentric circle
        if sc >= 0.6 * best_score and c[2] > best[2] and np.hypot(c[0] - best[0], c[1] - best[1]) < 0.15 * best[2]:
            best = c; best_score = sc
    return best

def _fit_shape(small, edge_pct=92):
    """Returns (cx, cy, a, b, angle_deg, support) in small-image pixels, or None."""
    xs, ys, nx, ny = _edge_points(small, edge_pct)
    res = _ransac_circle(xs, ys, nx, ny, small.shape[:2])
    if res is None:
        return None
    cx, cy, r, n, bins = res
    inl = _support(xs, ys, nx, ny, cx, cy, r, 0.08)
    a = b = r; ang = 0.0
    if inl.sum() >= 25 and bins >= 5:            # enough arc to trust an ellipse
        try:
            (ex, ey), (MA, ma), an = cv2.fitEllipse(np.stack([xs[inl], ys[inl]], 1).astype(np.float32))
            A, B = max(MA, ma) / 2, min(MA, ma) / 2
            if 0.6 * r < B and A < 1.4 * r and B / A > 0.5 and np.hypot(ex - cx, ey - cy) < 0.3 * r:
                cx, cy, a, b, ang = ex, ey, MA / 2, ma / 2, an
        except cv2.error:
            pass
    return cx, cy, a, b, ang, n * min(1.0, bins / 6)

def _draw_ellipse(shape, cx, cy, a, b, ang, scale=1.0):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, ((cx, cy), (2 * a * scale, 2 * b * scale), ang), 255, -1)
    return m

def method_geometry(img, scale=1.0, edge_pct=92):
    """Arc-based fit; works when the AO is cut by the frame. `scale` grows/shrinks the
    fitted shape - the natural knob for an ROC sweep (FP vs FN)."""
    small, s = _small(img)
    sh = _fit_shape(small, edge_pct)
    if sh is None:
        return np.zeros(img.shape[:2], np.uint8)
    cx, cy, a, b, ang, _ = sh
    return _draw_ellipse(img.shape[:2], cx / s, cy / s, a / s, b / s, ang, scale)


# ------------------------------------------------------------- Combined method
def _fit_ellipse_to_mask(m, margin=6):
    """Robust ellipse fit to the mask boundary, IGNORING boundary points that lie on the
    frame (so an object cut by the frame is fitted from its visible arc only)."""
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    P = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    H, W = m.shape
    ok = (P[:, 0] > margin) & (P[:, 0] < W - 1 - margin) & (P[:, 1] > margin) & (P[:, 1] < H - 1 - margin)
    P = P[ok]
    if len(P) < 30:
        return None
    try:
        for _ in range(3):                                   # fit, drop outliers, refit
            (ex, ey), (MA, ma), an = cv2.fitEllipse(P)
            c, sn = np.cos(np.deg2rad(an)), np.sin(np.deg2rad(an))
            u = (P[:, 0] - ex) * c + (P[:, 1] - ey) * sn
            v = -(P[:, 0] - ex) * sn + (P[:, 1] - ey) * c
            res = np.abs(np.hypot(u / (MA / 2), v / (ma / 2)) - 1)
            keep = res < max(0.06, np.percentile(res, 75))
            if keep.sum() < 20: break
            P = P[keep]
    except cv2.error:
        return None
    A_, B_ = max(MA, ma) / 2, min(MA, ma) / 2
    if B_ < 8 or A_ > 6 * max(H, W) or B_ / A_ < 0.4:
        return None
    return ex, ey, MA / 2, ma / 2, an, float(np.median(res))

def method_combined(img, offset=0.0, band=0.12, edge_pct=92, pad=0.03):
    """Colour gives candidate regions, geometry judges them.
    1. candidates: auto-selected channels x both polarities x (plain / bridge-cut) masks
    2. each candidate's visible boundary arc (frame-border points excluded) -> robust ellipse
    3. score = ellipse-likeness (IoU) + residual + support from real image edges + agreement
       with the independent RANSAC shape (method B)
    4. fuse: core = erode(E) is object (repairs holes), outside dilate(E) is background
       (rejects clutter), the band in between follows the colour mask.
    `offset` shifts the colour threshold; `band` is the width of the trusted-colour band."""
    small, s = _small(img)
    H, W = small.shape[:2]
    shape_b = _fit_shape(small, edge_pct)
    Eb = _draw_ellipse((H, W), *shape_b[:5]) if shape_b is not None else None
    # real edge map for support scoring
    xs, ys, _, _ = _edge_points(small, edge_pct)
    em = np.zeros((H, W), np.uint8); em[ys.astype(int), xs.astype(int)] = 255
    em = cv2.dilate(em, np.ones((5, 5), np.uint8)) > 0

    cands = []
    kb = max(5, int(0.05 * min(H, W)) | 1)
    bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kb, kb))
    for name, m in _colour_candidates(small, offset, top=6):
        cands.append(m)
        o = _largest_cc(cv2.morphologyEx(m, cv2.MORPH_OPEN, bridge))   # cut thin bridges to clutter
        if o.any() and (o > 0).sum() > 0.01 * o.size:
            cands.append(_fill_holes(o))
    best, best_sc = None, -1.0
    for m in cands:
        a = (m > 0).sum()
        if a < 0.01 * m.size or a > 0.92 * m.size:
            continue
        fit = _fit_ellipse_to_mask(m)
        if fit is None:
            continue
        E = _draw_ellipse((H, W), *fit[:5])
        iou = _iou(m > 0, E > 0)
        cont = np.zeros((H, W), np.uint8)
        cv2.drawContours(cont, cv2.findContours(E, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 255, 1)
        inner = _border_band((H, W), 6)
        pts = (cont > 0) & ~inner
        support = (em & pts).sum() / max(pts.sum(), 1)
        agree = _iou(E > 0, Eb > 0) if Eb is not None else 0.0
        sc = iou + 0.6 * support + 0.4 * agree - 2.0 * fit[5]
        if sc > best_sc:
            best_sc, best = sc, (m, fit, E)
    if best is None:                                      # fall back to method B, then A
        if Eb is not None:
            return _up(Eb, img.shape[:2])
        return method_colour(img, offset)
    A, fit, E = best
    k = max(3, int(band * min(fit[2], fit[3])) | 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    core, outer = cv2.erode(E, ker), cv2.dilate(E, ker)
    R = _clean(cv2.bitwise_or(core, cv2.bitwise_and(A, outer)), 5)   # rough fused region
    # --- smooth, even final shape: ellipse fitted to R, inflated to ENCLOSE the object ---
    f2 = _fit_ellipse_to_mask(R) or fit
    cx, cy, a, b, ang = f2[:5]
    yy, xx = np.nonzero(R)
    c, sn = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    u = (xx - cx) * c + (yy - cy) * sn
    v = -(xx - cx) * sn + (yy - cy) * c
    rho = np.hypot(u / a, v / b)
    grow = min(max(1.0, float(np.percentile(rho, 99.7))), 1.35) * (1.0 + pad)
    return _draw_ellipse(img.shape[:2], cx / s, cy / s, a / s, b / s, ang, grow)
