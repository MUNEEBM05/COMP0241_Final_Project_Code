import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths as P
import os, sys, pickle, cv2, numpy as np
import ao_segment_2 as S
from multiprocessing import Pool
S.V2_THRS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
class A: pass
a = A(); a.max_aspect = 4.0; a.seed = 0

def job(j):
    split, f, mp, cdir, probroot = j
    cf = os.path.join(cdir, f"{split}_{os.path.basename(f)}.pkl")
    if os.path.exists(cf): return
    img = cv2.imread(f); name = os.path.splitext(os.path.basename(f))[0]
    p8 = cv2.imread(f"{probroot}/{split}/prob/{name}.png", 0)
    gt = cv2.imread(mp, 0); gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
    valid = img.max(axis=2) > 8
    ells, X = S.candidate_pool(img, p8, a)
    C = []
    for e in ells:
        m = np.zeros(gt.shape, np.uint8); S.CG.draw_e(m, e, 255, -1); m = m > 0
        p, g = m[valid], gt[valid]
        C.append([(p & g).sum(), (p & ~g).sum(), (~p & g).sum(), (~p & ~g).sum()])
    empty = [0, 0, int(gt[valid].sum()), int((~gt[valid]).sum())]
    pickle.dump(dict(split=split, name=name, X=X[:, :18] if len(X) else X, ells=ells, C=np.array(C, np.int64).reshape(-1, 4), empty=empty), open(cf, "wb"))
    print(split, name, flush=True)

if __name__ == "__main__":
    cdir = sys.argv[1] if len(sys.argv) > 1 else P.POOL; os.makedirs(cdir, exist_ok=True)
    items = [it for it in S.collect(P.DATA) if it[2]]
    with Pool(4) as p: p.map(job, [(s, f, m, cdir, P.CV_MAPS) for s, f, m in items], chunksize=1)
