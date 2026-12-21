# Clearer 1d heatmap: bigger cells/values, short titles, legend for markers.
# Cell values transcribed from the original fig_1d_heat.png (3 d.p.); the diagonal matches summary_v2.json.
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
T = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
Jrows = {0.95: [.974,.974,.974,.974,.973,.971,.968,.961,.949,.940,.925,.897], 0.9: [.974,.974,.974,.974,.973,.972,.968,.961,.949,.939,.923],
 0.85: [.974,.974,.974,.974,.973,.972,.968,.961,.949,.938], 0.8: [.975,.975,.975,.974,.974,.972,.968,.961,.948],
 0.7: [.975,.975,.975,.975,.974,.973,.968,.961], 0.6: [.975,.975,.975,.975,.974,.973,.968], 0.5: [.975,.975,.975,.975,.974,.972],
 0.4: [.974,.974,.974,.973,.972], 0.3: [.970,.970,.970,.970], 0.2: [.963,.963,.963], 0.1: [.949,.948], 0.05: [.932]}
Irows = {0.95: [.966,.966,.966,.966,.966,.965,.963,.959,.951,.944,.932,.907], 0.9: [.966,.966,.966,.966,.966,.965,.963,.959,.951,.944,.930],
 0.85: [.966,.966,.966,.966,.966,.965,.963,.959,.950,.942], 0.8: [.967,.966,.966,.966,.966,.965,.963,.959,.950],
 0.7: [.966,.966,.966,.965,.965,.964,.962,.958], 0.6: [.964,.964,.964,.964,.963,.962,.960], 0.5: [.961,.961,.961,.960,.959,.957],
 0.4: [.955,.954,.954,.952,.950], 0.3: [.946,.944,.944,.941], 0.2: [.930,.928,.926], 0.1: [.898,.893], 0.05: [.859]}
def grid(rows):
    G = np.full((12, 12), np.nan)
    for th, vals in rows.items():
        for j, v in enumerate(vals): G[T.index(th), j] = v
    return G
panels = [('(a) Youden\'s $J$ = TPR $-$ FPR', grid(Jrows), (0.96, 0.9755), (1, 6), 0.974),
          ('(b) Mean IoU', grid(Irows), (0.95, 0.967), (0, 8), 0.966)]
plt.rcParams.update({'font.size': 10})
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
for ax, (title, G, (vmin, vmax), best, hand) in zip(axs, panels):
    cmap = plt.get_cmap('viridis').copy(); cmap.set_bad('white')
    im = ax.imshow(np.ma.masked_invalid(G), origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(12):
        for j in range(12):
            v = G[i, j]
            if np.isnan(v): continue
            frac = (min(max(v, vmin), vmax) - vmin) / (vmax - vmin)
            ax.text(j, i, f'{v:.3f}'[1:], ha='center', va='center', fontsize=8.6,
                    color='black' if frac > 0.45 else 'white', fontweight='bold' if (j, i) in [best, (3, 9)] else None)
    bj, bi = best
    ax.add_patch(Rectangle((bj - .5, bi - .5), 1, 1, fill=False, ec='red', lw=2.8))
    ax.add_patch(Rectangle((3 - .5, 9 - .5), 1, 1, fill=False, ec='white', lw=2.4, ls=(0, (2.5, 1.5))))
    ax.add_patch(Rectangle((3 - .5, 9 - .5), 1, 1, fill=False, ec='black', lw=0.8))
    ax.set_xticks(range(12)); ax.set_xticklabels([f'{t:g}' for t in T]); ax.set_yticks(range(12)); ax.set_yticklabels([f'{t:g}' for t in T])
    ax.set_xlabel('Lowest candidate threshold $t_{low}$'); ax.set_ylabel('Highest candidate threshold $t_{high}$')
    ax.set_title(title, fontsize=12.5, pad=6)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, extend='min'); cb.ax.tick_params(labelsize=9)
h = [Line2D([], [], ls='', marker='s', ms=13, mfc='none', mec='red', mew=2.5, label='Best value in the search'),
     Line2D([], [], ls='', marker='s', ms=13, mfc='none', mec='black', mew=1.2, label='Setting used in 1b (0.3 to 0.85)')]
fig.legend(handles=h, loc='upper center', ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig('fig_1d_heatmap.png', dpi=200)
