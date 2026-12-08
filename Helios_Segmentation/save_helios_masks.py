"""Run Sun segmentation on every image in a folder and save binary masks.

Usage:
    python run_masks.py                       # uses ./helios -> ./masks
    python run_masks.py helios masks combined # folder, output, method
Method options: colour | geometry | combined (default: combined)
Requires seg.py in the same folder.
"""
import sys
from pathlib import Path
import cv2
from seg_helios import method_colour, method_geometry, method_combined

METHODS = {"colour": method_colour, "geometry": method_geometry, "combined": method_combined}
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def main():
    in_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "Helios")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "masks")
    name = sys.argv[3] if len(sys.argv) > 3 else "combined"
    if name not in METHODS:
        sys.exit(f"Unknown method '{name}'. Choose from: {', '.join(METHODS)}")
    if not in_dir.is_dir():
        sys.exit(f"Folder not found: {in_dir.resolve()}")
    out_dir.mkdir(parents=True, exist_ok=True)
    fn = METHODS[name]

    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images found in {in_dir.resolve()}")

    ok = 0
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print(f"[skip] could not read {p.name}")
            continue
        mask = fn(img)
        frac = (mask > 0).mean()
        flag = "  <-- check: empty/very large mask" if frac < 0.01 or frac > 0.8 else ""
        cv2.imwrite(str(out_dir / f"{p.stem}.png"), mask)  # 0/255 binary PNG
        print(f"[ok] {p.name} -> {p.stem}.png  (Sun covers {frac:.1%}){flag}")
        ok += 1
    print(f"\nDone: {ok}/{len(files)} masks saved to {out_dir.resolve()}")

if __name__ == "__main__":
    main()
