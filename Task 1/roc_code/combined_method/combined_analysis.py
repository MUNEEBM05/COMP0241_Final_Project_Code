import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths as P
import os, glob, pickle, json, csv, numpy as np, cv2
from sklearn.ensemble import ExtraTreesRegressor
OUT = P.COMBINED_RESULTS; os.makedirs(OUT, exist_ok=True)
THRS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
R = sorted([pickle.load(open(f, 'rb')) for f in glob.glob(os.path.join(P.POOL, '*.pkl'))], key=lambda r: (r['split'], r['name']))
fr = np.array([int(r['name']) for r in R]); uf = np.unique(fr); np.random.default_rng(0).shuffle(uf)
fold = np.array([{x: i % 5 for i, x in enumerate(uf)}[x] for x in fr])
def iou_c(c): return c[..., 0] / np.maximum(c[..., 0] + c[..., 1] + c[..., 2], 1)
def feats(X):
    if len(X) == 0: return np.zeros((0, 23), np.float32)
    return np.column_stack([X] + [X[:, c] - X[:, c].max() for c in (5, 6, 7, 8, 15)])
pred = [None] * len(R)
for k in range(5):
    tr = [i for i in range(len(R)) if fold[i] != k and len(R[i]['X'])]
    m = ExtraTreesRegressor(300, min_samples_leaf=3, n_jobs=4, random_state=0).fit(
        np.vstack([feats(R[i]['X']) for i in tr]), np.concatenate([iou_c(R[i]['C']) for i in tr]))
    for i in range(len(R)):
        if fold[i] == k: pred[i] = (m, )
    # predict per subset later: store model per fold
    for i in range(len(R)):
        if fold[i] == k: pred[i] = m
def pick_counts(i, lo, hi):
    r = R[i]
    if len(r['X']) == 0: return np.array(r['empty'])
    sel = np.flatnonzero((r['X'][:, 0] >= lo - 1e-6) & (r['X'][:, 0] <= hi + 1e-6))
    if len(sel) == 0: return np.array(r['empty'])
    p = pred[i].predict(feats(r['X'][sel]))
    return r['C'][sel[int(np.argmax(p))]]
n = len(THRS)
G = np.zeros((len(R), n, n, 4), np.int64)
for i in range(len(R)):
    for a in range(n):
        for b in range(a, n):
            G[i, a, b] = pick_counts(i, THRS[a], THRS[b])
    if i % 50 == 0: print(i, flush=True)
hand = np.array([pick_counts(i, 0.3, 0.85) for i in range(len(R))])
pickle.dump(dict(G=G, hand=hand, names=[(r['split'], r['name']) for r in R]), open(OUT + '/grid_counts.pkl', 'wb'))
def J(c): return c[..., 0] / np.maximum(c[..., 0] + c[..., 2], 1) - c[..., 1] / np.maximum(c[..., 1] + c[..., 3], 1)
tot = G.sum(0); Jg = J(tot); Ig = iou_c(G).mean(0)
mask = np.triu(np.ones((n, n), bool)); Jg[~mask] = np.nan; Ig[~mask] = np.nan
print('hand J', J(hand.sum(0)), 'IoU', iou_c(hand).mean())
bi = np.unravel_index(np.nanargmax(Jg), Jg.shape); ii = np.unravel_index(np.nanargmax(Ig), Ig.shape)
print('best J', THRS[bi[0]], THRS[bi[1]], Jg[bi], Ig[bi]); print('best IoU', THRS[ii[0]], THRS[ii[1]], Jg[ii], Ig[ii])
print('diag (single t):'); [print(t, J(tot[a, a]), iou_c(G[:, a, a]).mean()) for a, t in enumerate(THRS)]
