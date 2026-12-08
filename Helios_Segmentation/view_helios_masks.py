"""Show each image next to its mask (and an overlay), side by side.

Usage:
    python view_masks.py                      # helios + masks, interactive viewer
    python view_masks.py helios masks         # custom folders
    python view_masks.py helios masks --save  # also save comparison PNGs to ./comparisons

Interactive controls: Right / Left arrow (or n / p) = next / previous, q = quit.
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def load_pairs(img_dir, mask_dir):
    pairs = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        m = next((mask_dir / f"{p.stem}{e}" for e in (".png", ".jpg", ".bmp")
                  if (mask_dir / f"{p.stem}{e}").exists()), None)
        if m is None:
            print(f"[warn] no mask for {p.name}")
            continue
        pairs.append((p, m))
    return pairs

def overlay(img, mask, color=(0, 255, 0), alpha=0.5):
    out = img.copy()
    sel = mask > 0
    out[sel] = ((1 - alpha) * out[sel] + alpha * np.array(color)).astype(np.uint8)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (255, 255, 255), 2)
    return out

def draw(axes, ip, mp):
    img = cv2.imread(str(ip))
    mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if img is None or mask is None:
        raise RuntimeError(f"Could not read {ip.name} or {mp.name}")
    if mask.shape != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    frac = (mask > 0).mean()
    views = [(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), f"Image: {ip.name}", None),
             (mask, f"Mask (Sun = {frac:.1%})", "gray"),
             (cv2.cvtColor(overlay(img, mask), cv2.COLOR_BGR2RGB), "Overlay", None)]
    for ax, (v, t, cm) in zip(axes, views):
        ax.clear(); ax.imshow(v, cmap=cm); ax.set_title(t, fontsize=10); ax.axis("off")

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    save = "--save" in sys.argv
    img_dir = Path(args[0] if len(args) > 0 else "Helios")
    mask_dir = Path(args[1] if len(args) > 1 else "masks")
    if not img_dir.is_dir() or not mask_dir.is_dir():
        sys.exit("Folder not found. Run run_masks.py first, or pass folder names.")
    pairs = load_pairs(img_dir, mask_dir)
    if not pairs:
        sys.exit("No image/mask pairs found.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    if save:
        out = Path("comparisons"); out.mkdir(exist_ok=True)
        for ip, mp in pairs:
            draw(axes, ip, mp); fig.tight_layout()
            fig.savefig(out / f"{ip.stem}_compare.png", dpi=100)
        print(f"Saved {len(pairs)} comparison images to {out.resolve()}")

    state = {"i": 0}
    def show():
        draw(axes, *pairs[state["i"]])
        fig.suptitle(f"{state['i'] + 1} / {len(pairs)}   (← → to navigate, q to quit)")
        fig.tight_layout(); fig.canvas.draw_idle()
    def on_key(e):
        if e.key in ("right", "n"): state["i"] = (state["i"] + 1) % len(pairs)
        elif e.key in ("left", "p"): state["i"] = (state["i"] - 1) % len(pairs)
        elif e.key == "q": plt.close(fig); return
        else: return
        show()
    fig.canvas.mpl_connect("key_press_event", on_key)
    show(); plt.show()

if __name__ == "__main__":
    main()
