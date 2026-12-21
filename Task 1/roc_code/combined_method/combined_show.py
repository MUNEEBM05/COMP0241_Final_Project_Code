import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths as P
import os, sys, glob, pickle, numpy as np, cv2, joblib
import ao_segment_2 as S
from sklearn.ensemble import ExtraTreesRegressor
OUT = P.COMBINED_RESULTS
S.V2_THRS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
R = {(r['split'], r['name']): r for r in (pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(P.POOL, '*.pkl')))}
def feats(X): return np.column_stack([X] + [X[:, c] - X[:, c].max() for c in (5, 6, 7, 8, 15)])
def iou_c(c): return c[..., 0] / np.maximum(c[..., 0] + c[..., 1] + c[..., 2], 1)
fr = sorted(R); frames = np.array([int(n) for _, n in fr]); uf = np.unique(frames); np.random.default_rng(0).shuffle(uf)
fold = {k: {x: i % 5 for i, x in enumerate(uf)}[int(k[1])] for k in fr}
def ranker(excl_fold=None):
    ks = [k for k in fr if len(R[k]['X']) and fold[k] != excl_fold]
    return ExtraTreesRegressor(300, min_samples_leaf=3, n_jobs=4, random_state=0).fit(
        np.vstack([feats(R[k]['X']) for k in ks]), np.concatenate([iou_c(R[k]['C']) for k in ks]))
def pick(X, ells, m, lo, hi):
    sel = np.flatnonzero((X[:, 0] >= lo - 1e-6) & (X[:, 0] <= hi + 1e-6))
    return ells[sel[int(np.argmax(m.predict(feats(X[sel]))))]]
SET = [('hand-picked 1b: t 0.3-0.85', 0.3, 0.85), ('search best (Youden J): t 0.1-0.6', 0.1, 0.6)]
def tile(img0, e, gt, label, prob=None):
    m = np.zeros(img0.shape[:2], np.uint8); S.CG.draw_e(m, e, 255, -1); m = m > 0
    t = img0.copy(); ov = t.copy(); ov[m] = (0, 0, 255); t = cv2.addWeighted(t, 0.6, ov, 0.4, 0)
    c, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, c, -1, (0, 255, 255), 3)
    if gt is not None:
        g, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(t, g, -1, (0, 255, 0), 3)
        label += f'   IoU={float((m & gt).sum() / max((m | gt).sum(), 1)):.3f}'
    t = cv2.resize(t, (900, int(900 * t.shape[0] / t.shape[1])))
    cv2.rectangle(t, (0, 0), (900, 34), (0, 0, 0), -1); cv2.putText(t, label, (8, 24), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    return t
def probtile(p8, shape):
    pm = cv2.applyColorMap(cv2.resize(p8, (900, int(900 * shape[0] / shape[1]))), cv2.COLORMAP_VIRIDIS)
    cv2.rectangle(pm, (0, 0), (900, 34), (0, 0, 0), -1); cv2.putText(pm, 'second-forest probability map', (8, 24), 0, 0.62, (255, 255, 255), 2, cv2.LINE_AA); return pm
rows = []
for sp, nm in [('Medium', '000041'), ('Hard', '000047')]:
    r = R[(sp, nm)]; m = ranker(fold[(sp, nm)])     # held-out ranker, as in the search
    img = cv2.imread(f'{P.DATA}/{sp}/images/{nm}.png'); gt = cv2.imread(f'{P.DATA}/{sp}/masks/{nm}.png', 0) > 127
    p8 = cv2.imread(f'{P.CV_MAPS}/{sp}/prob/{nm}.png', 0)
    row = [probtile(p8, img.shape)] + [tile(img, pick(r['X'], r['ells'], m, lo, hi), gt, f'{sp} {nm}  {lab}') for lab, lo, hi in SET]
    cv2.imwrite(f'{OUT}/compare_{sp}_{nm}.jpg', np.hstack(row)); rows.append(np.hstack(row))
# captured Sun photo: model trained on all data, hue shift 85, ranker trained on all 355 images
S.HUE_SHIFT = 85
model = joblib.load(P.MODEL)
img0 = cv2.imread(P.SUN_PHOTO); img, F, v, _ = S.load('x', P.SUN_PHOTO, None)
p8 = cv2.resize(S.predict_v2(model, F, v), (img.shape[1], img.shape[0]))
class A: pass
a = A(); a.max_aspect = 4.0; a.seed = 0
ells, X = S.candidate_pool(img, p8, a); X = X[:, :18]
m = ranker(None)
row = [probtile(p8, img.shape)] + [tile(img0, pick(X, ells, m, lo, hi), None, f'Sun photo (captured)  {lab}') for lab, lo, hi in SET]
cv2.imwrite(f'{OUT}/compare_sun_photo.jpg', np.hstack(row)); rows.append(np.hstack(row))
cv2.imwrite(f'{OUT}/compare_all.jpg', np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
