#!/usr/bin/env python3
"""
Task 1c - ROC curves for the three Task 1a segmentation methods, all on one plot.

For each method ONE key parameter is swept and every other setting stays at its default. At each value the
full pipeline is run on every test image, and pixels are counted against the ground-truth masks:
    TPR = TP / (TP + FN)    (share of AO pixels found)
    FPR = FP / (FP + TN)    (share of background pixels wrongly marked as AO)
Counts are pooled over all images before dividing.

Methods and the parameter varied
  1. YCrCb + Otsu + Canny/RANSAC ellipse (ycrcb_ellipse.py)      -> Otsu threshold offset (-90 ... +90)
  2. 3 colour spaces + Otsu + ellipse selector (colour code inside ao_segment_2.py)
                                                                  -> Otsu threshold offset (-90 ... +90)
  3. Random forest + ellipse (ao_segment_2.py)                    -> forest probability threshold (0.02 ... 0.98)
     needs CROSS-VALIDATED probability maps, so every image is scored by a forest that never saw it:
         python ao_segment_2.py cv --data Dataset_25 --out results_cv      (writes results_cv/<split>/prob/*.png)
     The raw forest map (before the ellipse step) is also drawn, dashed, for reference.

Usage (run from the 'Task 1' folder; ycrcb_ellipse.py sits beside this file, ao_segment_2.py one folder up)
  python roc_code/roc_curves.py --data Dataset_25 --rf-prob results_cv --out roc_results
  python roc_code/roc_curves.py --data Dataset_25 --rf-prob results_cv --out roc_results --methods ycrcb rf   # subset
  python roc_code/roc_curves.py ... --step 3      # every 3rd image only, for a quick look
  The full run takes a while (about 1.5 h on 4 cores). Each image's counts are cached in <out>/cache, so if it is
  stopped, run the same command again and it carries on where it left off.
Outputs: roc_results/roc_curves.png, roc_points.csv (every point), summary.txt (AUC per method)
"""
import argparse, csv, os, sys
from multiprocessing import Pool
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))   # Task 1 folder (ao_segment_2.py)

OFFSETS = [-90, -60, -30, -15, 0, 15, 30, 60, 90]
RF_THRS = [0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.98]
NAMES = {"ycrcb": "1. YCrCb + Otsu + ellipse",
         "colour3": "2. 3 colour spaces + Otsu + ellipse selector",
         "rf": "3. Random forest + ellipse"}
PARAM = {"ycrcb": "Otsu offset", "colour3": "Otsu offset", "rf": "probability threshold"}
DEFAULT = {"ycrcb": 0, "colour3": 0, "rf": "default"}


# ------------------------------------------------------------------ the three methods: image -> mask
def ycrcb_mask(img, off):
    import ycrcb_ellipse as Y
    saved = sys.argv
    sys.argv = ["x", "--data", ".", "--out", "."]
    try:
        a = Y.args_()
    finally:
        sys.argv = saved
    a.blur |= 1
    a.otsu_offset = off
    ref = Y.REFS[a.ao][1:]
    rng = np.random.default_rng(0)
    h, w = img.shape[:2]
    valid = Y.valid_mask(img); bz = Y.border_zone(valid)
    m, score, blur, _ = Y.colour_mask(img, valid, a, ref)
    best_key, e = None, None
    for rank, (s, b, be) in enumerate(Y.pick_blob(m, score, valid, bz, a)):   # same decision as ycrcb_ellipse.main
        r = Y.fit(b, be, blur, valid, bz, a, rng)
        key = (s * (0.5 + (r[2] if r[1] == "ransac_ellipse" else 0)), -rank)
        if best_key is None or key > best_key:
            best_key, e = key, r[0]
    out = np.zeros((h, w), np.uint8)
    if e is not None:
        Y.draw_e(out, e, 255, -1)
    return out > 0


def colour3_mask(img, off):
    import ao_segment_2 as S
    a = S.args_(["--data", ".", "--out", "."]); a.blur |= 1
    a.otsu_offset = off
    e, _, _ = S.segment(img, a, S.REFS["earth"][1:], np.random.default_rng(0))
    out = np.zeros(img.shape[:2], np.uint8)
    if e is not None:
        S.draw_e(out, e, 255, -1)
    return out > 0


def rf_mask(img, prob8, thr):
    """thr = 'default' -> the shipped settings (thresholds 0.5/0.7/0.85); else ONE threshold used everywhere,
    including the low-confidence fallback."""
    import ao_segment_2 as S
    thrs = ["0.5", "0.7", "0.85"] if thr == "default" else [str(thr)]
    a = S.args_(["--data", ".", "--out", ".", "--spaces", "rf", "--rf-thrs", *thrs,
                 "--max-aspect", "4", "--soft-gamma", "2"]); a.blur |= 1
    S.RF_PROB[0] = prob8
    ref = S.REFS["earth"][1:]
    rng = np.random.default_rng(0)
    vv = cv2.resize(S.valid_mask(img).astype(np.uint8), (prob8.shape[1], prob8.shape[0]),
                    interpolation=cv2.INTER_NEAREST) > 0
    pv = prob8[vv].astype(np.float32) / 255
    core = (pv > 0.85).sum() / max((pv > 0.5).sum(), 1)
    if core >= a.min_core:
        e, _, _ = S.segment_rf(img, a, ref, rng)
    else:                       # glass / haze fallback (same as ao_segment), at this threshold
        a.rf_select, a.rf_smooth, a.max_aspect = "colour", 0.0, 3.0
        a.rf_thr = 0.5 if thr == "default" else float(thr)
        e, _, _ = S.segment(img, a, ref, rng)
    out = np.zeros(img.shape[:2], np.uint8)
    if e is not None:
        S.draw_e(out, e, 255, -1)
    return out > 0


# ------------------------------------------------------------------ one image: counts for every parameter value
def counts(pred, gt, valid):
    p, g = pred[valid], gt[valid]
    return np.array([(p & g).sum(), (p & ~g).sum(), (~p & g).sum(), (~p & ~g).sum()], np.int64)  # TP FP FN TN


def work(job):
    split, f, mp, methods, rf_prob, cache_dir = job
    import pickle
    cf = os.path.join(cache_dir, f"{split}_{os.path.basename(f)}_{'-'.join(methods)}.pkl")
    if os.path.exists(cf):                  # already done in an earlier (interrupted) run
        return pickle.load(open(cf, "rb"))
    img = cv2.imread(f)
    gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
    if gt.shape != img.shape[:2]:
        gt = cv2.resize(gt, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    gt = gt > 127
    valid = img.max(axis=2) > 8            # black padding is not scored
    res = {}
    if "ycrcb" in methods:
        res["ycrcb"] = {o: counts(ycrcb_mask(img, o), gt, valid) for o in OFFSETS}
    if "colour3" in methods:
        res["colour3"] = {o: counts(colour3_mask(img, o), gt, valid) for o in OFFSETS}
    if "rf" in methods:
        name = os.path.splitext(os.path.basename(f))[0]
        pf = os.path.join(rf_prob, split, "prob", name + ".png")
        if not os.path.exists(pf):
            pf = os.path.join(rf_prob, split, name + ".png")
        p8 = cv2.imread(pf, cv2.IMREAD_GRAYSCALE)
        if p8 is None:
            raise SystemExit(f"missing probability map {pf} - run: python ao_segment_2.py cv --data <data> --out <rf-prob>")
        res["rf"] = {t: counts(rf_mask(img, p8, t), gt, valid) for t in RF_THRS + ["default"]}
        pf_full = cv2.resize(p8, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        res["rf_raw"] = (np.bincount(pf_full[valid & gt], minlength=256), np.bincount(pf_full[valid & ~gt], minlength=256))
    pickle.dump(res, open(cf + ".tmp", "wb")); os.replace(cf + ".tmp", cf)
    print(f"{split:7s} {os.path.basename(f)}", flush=True)
    return res


def rates(c):
    tp, fp, fn, tn = c
    return fp / max(fp + tn, 1), tp / max(tp + fn, 1)


def auc(fpr, tpr):
    pts = sorted(zip([0.0] + list(fpr) + [1.0], [0.0] + list(tpr) + [1.0]))
    x = np.array([p[0] for p in pts]); y = np.maximum.accumulate(np.array([p[1] for p in pts]))
    return float(np.trapz(y, x)) if hasattr(np, "trapz") else float(np.trapezoid(y, x))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None)
    p.add_argument("--rf-prob", default=None, help="output folder of 'ao_segment_2.py cv' (holds <split>/prob/*.png)")
    p.add_argument("--out", default="roc_results")
    p.add_argument("--methods", nargs="+", choices=list(NAMES), default=list(NAMES))
    p.add_argument("--step", type=int, default=1, help="use every N-th image (quick look)")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--replot", action="store_true", help="only redraw the plot from <out>/roc_counts.pkl")
    a = p.parse_args()
    import pickle
    os.makedirs(a.out, exist_ok=True)
    pk = os.path.join(a.out, "roc_counts.pkl")
    if a.replot:
        results, n_img, a.methods = pickle.load(open(pk, "rb"))
    else:
        if "rf" in a.methods and not a.rf_prob:
            sys.exit("method rf needs --rf-prob <folder from 'python ao_segment_2.py cv --out <folder>'>")
        import ao_segment_2 as S
        items = [it for it in S.collect(a.data) if it[2]][::a.step]
        if not items:
            sys.exit(f"no images with masks found in {os.path.abspath(a.data)}")
        print(f"{len(items)} images, methods: {', '.join(a.methods)}", flush=True)
        cache_dir = os.path.join(a.out, "cache"); os.makedirs(cache_dir, exist_ok=True)
        jobs = [(s, f, m, a.methods, a.rf_prob, cache_dir) for s, f, m in items]
        with Pool(a.workers) as pool:
            results = pool.map(work, jobs, chunksize=1)
        n_img = len(items)
        pickle.dump((results, n_img, a.methods), open(pk, "wb"))
    rows, curves, lines = [], {}, []
    for meth in a.methods:
        vals = RF_THRS if meth == "rf" else OFFSETS
        tot = {v: sum(r[meth][v] for r in results) for v in vals + ([DEFAULT[meth]] if meth == "rf" else [])}
        fpr, tpr = zip(*[rates(tot[v]) for v in vals])
        curves[meth] = (vals, fpr, tpr, rates(tot[DEFAULT[meth]]))
        for v in tot:
            fp_, tp_ = rates(tot[v]); tp, fp, fn, tn = tot[v]
            rows.append(dict(method=NAMES[meth], parameter=PARAM[meth], value=v, FPR=round(fp_, 5), TPR=round(tp_, 5),
                             IoU_pooled=round(tp / max(tp + fp + fn, 1), 4)))
        lines.append(f"{NAMES[meth]:48s} vary {PARAM[meth]:22s} AUC={auc(fpr, tpr):.3f}  "
                     f"default point FPR={curves[meth][3][0]:.4f} TPR={curves[meth][3][1]:.3f}")
    if "rf" in a.methods:
        pos = sum(r["rf_raw"][0] for r in results); neg = sum(r["rf_raw"][1] for r in results)
        tpr_r = pos[::-1].cumsum()[::-1] / pos.sum(); fpr_r = neg[::-1].cumsum()[::-1] / neg.sum()
        curves["rf_raw"] = (fpr_r, tpr_r)
        lines.append(f"{'   (raw forest probability map, before ellipse)':48s} vary {'probability threshold':22s} "
                     f"AUC={auc(fpr_r, tpr_r):.3f}")
    with open(os.path.join(a.out, "roc_points.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    open(os.path.join(a.out, "summary.txt"), "w").write(f"{n_img} images\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"ycrcb": "#1f77b4", "colour3": "#ff7f0e", "rf": "#2ca02c"}
    allf = [x for m_ in a.methods for x in curves[m_][1]]
    zx = min(0.2, max(0.02, float(np.percentile(allf, 75)) * 1.3))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, zoom in zip(axes, (False, True)):
        for meth in a.methods:
            vals, fpr, tpr, dflt = curves[meth]
            o = sorted(range(len(vals)), key=lambda i: (fpr[i], tpr[i]))      # ROC line runs in FPR order
            ax.plot([0] + [fpr[i] for i in o] + [1], [0] + [tpr[i] for i in o] + [1], "-o", ms=3.5, color=col[meth],
                    label=f"{NAMES[meth]} (vary {PARAM[meth]}, AUC {auc(fpr, tpr):.3f})")
            ax.plot(*dflt, "*", ms=14, color=col[meth], mec="k")
            if zoom:
                for v, x, y in zip(vals, fpr, tpr):
                    if x <= zx:
                        ax.annotate(str(v), (x, y), textcoords="offset points", xytext=(4, -9), fontsize=7, color=col[meth])
        if "rf_raw" in curves:
            ax.plot(*curves["rf_raw"], "--", color=col["rf"], alpha=0.6, lw=1,
                    label="   raw forest map, before ellipse step (reference)")
        ax.plot([0, 1], [0, 1], ":", color="grey", lw=1)
        ax.set_xlabel("False positive rate (background pixels marked AO)")
        ax.set_ylabel("True positive rate (AO pixels found)")
        if zoom:
            ax.set_xlim(0, zx); ax.set_ylim(0.5, 1.0); ax.set_title(f"Zoom: FPR 0-{zx:.2f} (labels = parameter value)")
        else:
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.0); ax.set_title(f"Pixel ROC on {n_img} test images (star = default setting)")
            ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, "roc_curves.png"), dpi=150)
    print(f"saved {os.path.join(a.out, 'roc_curves.png')}")


if __name__ == "__main__":
    main()
