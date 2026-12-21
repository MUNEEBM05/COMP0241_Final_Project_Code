import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths as P
import pickle, numpy as np, json, csv, cv2, os, glob
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = P.COMBINED_RESULTS
THRS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
D = pickle.load(open(OUT + '/grid_counts.pkl', 'rb')); G, hand, names = D['G'], D['hand'], D['names']
n = len(THRS)
def rates(c): tp, fp, fn, tn = c; return fp / max(fp + tn, 1), tp / max(tp + fn, 1)
def J(c): return c[..., 0] / np.maximum(c[..., 0] + c[..., 2], 1) - c[..., 1] / np.maximum(c[..., 1] + c[..., 3], 1)
def iou(c): return c[..., 0] / np.maximum(c[..., 0] + c[..., 1] + c[..., 2], 1)
def auc(f, t):
    pts = sorted(zip([0.0] + list(f) + [1.0], [0.0] + list(t) + [1.0])); x = np.array([p[0] for p in pts]); y = np.maximum.accumulate([p[1] for p in pts])
    return float(np.trapezoid(y, x) if hasattr(np, 'trapezoid') else np.trapz(y, x))
# ---- 1c
res, n_img, meths = pickle.load(open(os.path.join(P.ROC_RESULTS, 'roc_counts.pkl'), 'rb'))
OFF = [-90, -60, -30, -15, 0, 15, 30, 60, 90]
curves = {}
for m in ('ycrcb', 'colour3'):
    tot = {v: sum(r[m][v] for r in res) for v in OFF}
    f, t = zip(*[rates(tot[v]) for v in OFF]); curves[m] = (OFF, f, t, rates(tot[0]))
tot = G.sum(0)
f, t = zip(*[rates(tot[a, a]) for a in range(n)]); curves['v2'] = (THRS, f, t, rates(hand.sum(0)))
# raw stage-2 map ROC
pos = np.zeros(256); neg = np.zeros(256)
for s, nm in names:
    p = cv2.imread(f'{P.CV_MAPS}/{s}/prob/{nm}.png', 0); g = cv2.imread(f'{P.DATA}/{s}/masks/{nm}.png', 0) > 127
    im = cv2.imread(f'{P.DATA}/{s}/images/{nm}.png'); v = im.max(2) > 8
    pos += np.bincount(p[v & g], minlength=256); neg += np.bincount(p[v & ~g], minlength=256)
rawt = pos[::-1].cumsum()[::-1] / pos.sum(); rawf = neg[::-1].cumsum()[::-1] / neg.sum()
NAMES = {'ycrcb': '1. YCrCb + Otsu + ellipse (vary Otsu offset)', 'colour3': '2. 3 colour spaces + Otsu + ellipse selector (vary Otsu offset)',
         'v2': 'Combined method: two forests + learned pick (vary candidate threshold)'}
col = {'ycrcb': '#1f77b4', 'colour3': '#ff7f0e', 'v2': '#2ca02c'}
lines = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
for ax, zoom in zip(axes, (False, True)):
    for m in ('ycrcb', 'colour3', 'v2'):
        vals, f, t, d = curves[m]; o = sorted(range(len(vals)), key=lambda i: (f[i], t[i]))
        A = auc(f, t)
        ax.plot([0] + [f[i] for i in o] + [1], [0] + [t[i] for i in o] + [1], '-o', ms=3.5, color=col[m], label=f'{NAMES[m]}, AUC {A:.3f}')
        ax.plot(*d, '*', ms=14, color=col[m], mec='k')
        if zoom:
            for v, x, y in zip(vals, f, t):
                if x <= 0.04 and y >= 0.5: ax.annotate(str(v), (x, y), textcoords='offset points', xytext=(4, -9), fontsize=7, color=col[m])
        if not zoom: lines.append(f'{NAMES[m]:75s} AUC={A:.3f} default FPR={d[0]:.4f} TPR={d[1]:.3f}')
    ax.plot(rawf, rawt, '--', color=col['v2'], alpha=0.6, lw=1, label='   raw second-forest map, before the ellipse step (reference)')
    ax.plot([0, 1], [0, 1], ':', color='grey', lw=1)
    ax.set_xlabel('False positive rate (background pixels marked AO)'); ax.set_ylabel('True positive rate (AO pixels found)'); ax.grid(alpha=0.3)
    if zoom: ax.set_xlim(0, 0.04); ax.set_ylim(0.5, 1); ax.set_title('Zoom: FPR 0-0.04 (labels = parameter value)')
    else: ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title(f'Pixel ROC on {len(names)} test images (star = default setting)'); ax.legend(loc='lower right', fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT + '/roc_curves_combined.png', dpi=150)
lines.append(f"{'   raw second-forest map':75s} AUC={auc(rawf, rawt):.3f}")
# ---- 1d
Jg = J(tot).astype(float); Ig = iou(G).mean(0)
mask = np.triu(np.ones((n, n), bool)); Jg[~mask] = np.nan; Ig[~mask] = np.nan
bj = np.unravel_index(np.nanargmax(Jg), Jg.shape); bi = np.unravel_index(np.nanargmax(Ig), Ig.shape)
Jh, Ih = float(J(hand.sum(0))), float(iou(hand).mean())
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, M, title, b, hv in ((axes[0], Jg, "Youden's J = TPR - FPR (pooled pixels)", bj, Jh), (axes[1], Ig, 'Mean IoU per image', bi, Ih)):
    vals = M[mask]; lo_ = np.nanpercentile(vals, 20)
    im = ax.imshow(M.T, origin='lower', cmap='viridis', vmin=lo_, vmax=np.nanmax(M))
    for a in range(n):
        for c in range(a, n):
            ax.text(a, c, f'{M[a, c]:.3f}', ha='center', va='center', fontsize=6, color='k' if M[a, c] > lo_ + 0.6 * (np.nanmax(M) - lo_) else 'w')
    ax.add_patch(plt.Rectangle((b[0] - .5, b[1] - .5), 1, 1, fill=False, ec='red', lw=2.5))
    ax.add_patch(plt.Rectangle((THRS.index(0.3) - .5, THRS.index(0.85) - .5), 1, 1, fill=False, ec='white', lw=2, ls='--'))
    ax.set_xticks(range(n)); ax.set_xticklabels(THRS, fontsize=8); ax.set_yticks(range(n)); ax.set_yticklabels(THRS, fontsize=8)
    ax.set_xlabel('lowest candidate threshold  t_low'); ax.set_ylabel('highest candidate threshold  t_high')
    ax.set_title(f'{title}\nred = max {M[b]:.3f} (t_low={THRS[b[0]]}, t_high={THRS[b[1]]});  white dashed = hand-picked 0.3-0.85: {hv:.3f}', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle('Parameter search for the combined method on 355 test images, cross-validated')
fig.tight_layout(); fig.savefig(OUT + '/param_heatmap_combined.png', dpi=150)
summ = dict(best_by_youden=dict(t_low=THRS[bj[0]], t_high=THRS[bj[1]], J=float(Jg[bj]), mean_iou=float(Ig[bj])),
            best_by_mean_iou=dict(t_low=THRS[bi[0]], t_high=THRS[bi[1]], J=float(Jg[bi]), mean_iou=float(Ig[bi])),
            hand_picked=dict(t_low=0.3, t_high=0.85, J=Jh, mean_iou=Ih), roc=lines,
            single_threshold={str(t): dict(J=float(J(tot[a, a])), mean_iou=float(iou(G[:, a, a]).mean())) for a, t in enumerate(THRS)})
sp = np.array([s for s, _ in names])
for key, (a, c) in (('by_split_best', bj),):
    summ[key] = {s: dict(hand=float(iou(hand[sp == s]).mean()), best=float(iou(G[sp == s, a, c]).mean())) for s in ('Easy', 'Medium', 'Hard')}
json.dump(summ, open(OUT + '/summary_combined.json', 'w'), indent=2); print(json.dumps(summ, indent=2))
per = [dict(split=s, image=nm, iou_hand=round(float(iou(hand[i])), 4), iou_best=round(float(iou(G[i, bj[0], bj[1]])), 4)) for i, (s, nm) in enumerate(names)]
for p in per: p['diff'] = round(p['iou_best'] - p['iou_hand'], 4)
with open(OUT + '/per_image_combined.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(per[0])); w.writeheader(); w.writerows(sorted(per, key=lambda d: d['diff']))
