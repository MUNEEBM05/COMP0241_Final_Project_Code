# Compact pipeline diagram: equal row heights, two-line boxes, no tree drawing.
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
TXT = "#191919"; SEC = "#666666"
C = {"col": "#d6e6fa", "geo": "#fde1d2", "ml": "#c8f0e6", "out": "#eeeeee"}
E = {"col": "#257de0", "geo": "#f47230", "ml": "#00a888", "out": "#9c9c9c"}
fig, ax = plt.subplots(figsize=(7.2, 2.15), dpi=300); ax.set_xlim(0, 10); ax.set_ylim(0.05, 3.05); ax.axis("off")
x0, bw, gap = 1.02, 1.62, .18
X = [x0 + j * (bw + gap) for j in range(5)]
h = .56
def box(j, y, t, k):
    x = X[j]; ax.add_patch(FancyBboxPatch((x, y - h / 2), bw, h, boxstyle="round,pad=0,rounding_size=.06", fc=C[k], ec=E[k], lw=.7))
    ax.text(x + bw / 2, y, t, ha="center", va="center", fontsize=6.6, color=TXT, linespacing=1.1)
def arr(j, y): ax.annotate("", xy=(X[j + 1] - .02, y), xytext=(X[j] + bw + .02, y), arrowprops=dict(arrowstyle="-|>", color=SEC, lw=.7, mutation_scale=6))
def tag(j, y, t, k): ax.text(X[j] + bw - .05, y - h / 2 + .045, t, ha="right", va="bottom", fontsize=5.0, color=E[k], fontweight="bold")
rows = [
 ("Method 1", [("Blur, YCrCb", "col"), ("Colour score vs\nAO reference", "col"), ("Otsu threshold\n→ blob", "col"), ("Canny + RANSAC\nellipse", "geo"), ("Filled ellipse", "out")]),
 ("Method 2", [("Colour score in\nYCrCb, Lab, HSV", "col"), ("Best blob + convex\nhull per space", "col"), ("Ellipse per\ncandidate (≤6)", "geo"), ("Rank: rim edges ×\ncontrast × size", "geo"), ("Best ellipse", "out")]),
 ("Method 3", [("24 features per pixel\n(colour, texture, edges)", "ml"), ("Random forest (150\ntrees) → AO probability", "ml"), ("Cut at\n0.5 / 0.7 / 0.85", "ml"), ("Ellipses fitted\nto map regions", "geo"), ("Best-covering\nellipse", "out")]),
 ("Combined\n(1b)", [("Method 3 forest\n→ first map", "ml"), ("2nd forest (+10 map\nfeatures) → clean map", "ml"), ("Cut at 6 levels\n(0.3–0.85)", "ml"), ("~50 candidate ellipses\n(M1 + M2 fitting)", "geo"), ("Predict each IoU\n→ best ellipse", "ml")]),
]
for i, (name, bs) in enumerate(rows):
    y = 2.72 - i * .72
    ax.text(.03, y, name, va="center", ha="left", fontsize=7.4, fontweight="bold", color=TXT, linespacing=1.05)
    for j, (t, k) in enumerate(bs):
        box(j, y, t, k)
        if j < 4: arr(j, y)
fig.legend(handles=[Patch(fc=C["col"], ec=E["col"], label="Colour rules"), Patch(fc=C["geo"], ec=E["geo"], label="Ellipse fitting"),
                    Patch(fc=C["ml"], ec=E["ml"], label="Learned from training masks"), Patch(fc=C["out"], ec=E["out"], label="Output mask")],
           loc="lower center", ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(.5, -.015), handlelength=1.4)
plt.subplots_adjust(left=.005, right=.995, top=.995, bottom=.085)
fig.savefig("fig_1a_pipelines.png", dpi=300)
