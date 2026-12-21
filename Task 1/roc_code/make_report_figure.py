# 1c ROC, original two-panel layout with a larger legend on top and clearer labels.
import csv, json
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths as P
rows = list(csv.DictReader(open(os.path.join(P.ROC_RESULTS, 'roc_points.csv'))))
def get(prefix):
    v, f, t = [], [], []
    for r in rows:
        if r['method'].startswith(prefix) and r['value'] != 'default': v.append(float(r['value']) if prefix == '3.' else int(r['value'])); f.append(float(r['FPR'])); t.append(float(r['TPR']))
    return v, f, t
J = json.load(open(os.path.join(P.COMBINED_RESULTS, 'summary_combined.json')))['single_threshold']
fpr_c = {0.05: 0.0565, 0.1: 0.0396, 0.2: 0.02414, 0.3: 0.01692, 0.4: 0.01191, 0.5: 0.00887, 0.6: 0.00628,
         0.7: 0.00428, 0.8: 0.0027, 0.85: 0.00151, 0.9: 0.00117, 0.95: 0.00136}
tc = sorted(fpr_c)
S = [('Method 1: YCrCb (AUC 0.914)', '#1f77b4', get('1.'), (0.01259, 0.79763)),
     ('Method 2: three colour spaces (AUC 0.937)', '#ff7f0e', get('2.'), (0.02095, 0.89652)),
     ('Method 3: random forest (AUC 0.980)', '#9467bd', get('3.'), (0.00413, 0.93287)),
     ('Combined method (AUC 0.993)', '#2ca02c', (tc, [fpr_c[t] for t in tc], [J[str(t)]['J'] + fpr_c[t] for t in tc]), (0.0057, 0.980))]
OFFS = {('#2ca02c', 0.1): (-14, 5), ('#2ca02c', 0.2): (-6, 5), ('#2ca02c', 0.3): (-6, 5), ('#2ca02c', 0.4): (-6, 5), ('#2ca02c', 0.5): (-6, 5), ('#2ca02c', 0.7): (-6, 6), ('#2ca02c', 0.95): (-30, -6), ('#ff7f0e', -15): (-4, 7), ('#1f77b4', -30): (6, 2), ('#1f77b4', -15): (6, 2), ('#1f77b4', 0): (6, -14), ('#9467bd', 0.5): (2, -15), ('#9467bd', 0.7): (6, -12), ('#9467bd', 0.1): (-16, -15), ('#9467bd', 0.3): (5, -14)}
plt.rcParams.update({'font.size': 11})
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
for ax, zoom in zip(axes, (False, True)):
    for lab, c, (v, f, t), d in S:
        o = sorted(range(len(v)), key=lambda i: (f[i], t[i]))
        ax.plot([0] + [f[i] for i in o] + [1], [0] + [t[i] for i in o] + [1], '-o', ms=4.5, lw=2, color=c, label=lab)
        ax.plot(*d, '*', ms=17, color=c, mec='k', zorder=5)
        if zoom:
            for val, x, y in zip(v, f, t):
                if x <= 0.04 and y >= 0.5 and not (c == '#2ca02c' and val in (0.6, 0.8, 0.85, 0.9, 0.95)):
                    ax.annotate(f'{val:g}' if isinstance(val, float) else f'{val:+d}'.replace('+0', '0'), (x, y),
                                textcoords='offset points', xytext=OFFS.get((c, val), (5, -12)), fontsize=9, color=c, fontweight='bold')
    ax.plot([0, 1], [0, 1], ':', color='grey', lw=1)
    ax.set_xlabel('False positive rate (background pixels marked as AO)')
    ax.set_ylabel('True positive rate (AO pixels found)'); ax.grid(alpha=0.3)
    if zoom:
        ax.set_xlim(0, 0.04); ax.set_ylim(0.5, 1.012); ax.set_title('(b) Zoom on the grey box in (a)', fontsize=12)
    else:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_title('(a) Full ROC', fontsize=12)
        ax.add_patch(Rectangle((0, 0.5), 0.04, 0.5, fc='0.85', ec='0.4', lw=1, zorder=0))
h, l = axes[0].get_legend_handles_labels()
h.append(plt.Line2D([], [], ls='', marker='*', ms=15, mfc='white', mec='k')); l.append('Chosen operating point')
fig.legend(h, l, loc='upper center', ncol=3, fontsize=11.5, frameon=True, edgecolor='0.6', bbox_to_anchor=(0.5, 1.0))
fig.text(0.01, 0.005, 'Star = chosen operating point (used in 1a/1b): Methods 1 and 2, Otsu offset 0 (plain Otsu); Method 3, thresholds 0.5, 0.7 and 0.85 together;\n'
         'combined method, candidate thresholds 0.3 to 0.85 together.',
         ha='left', va='bottom', fontsize=10, color='0.2')
fig.tight_layout(rect=(0, 0.07, 1, 0.86))
fig.savefig(os.path.join(P.TASK1, 'fig_1c_roc.png'), dpi=200)
