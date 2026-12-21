import sys, numpy as np, cv2, joblib
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # Task 1 folder
import ao_segment_2 as A
CG = A   # the colour/geometry helpers live inside ao_segment_2.py
from argparse import Namespace
from PIL import Image, ImageDraw, ImageFont
img_p = '../../Dataset_25/Dataset_25/Hard/images/000134.png'; gt_p = '../../Dataset_25/Dataset_25/Hard/masks/000134.png'
model = joblib.load('ao_rf_without_134.joblib')   # made by make_model_without_134.py
img, F, v, _ = A.load('Hard', img_p, gt_p)
h, w = img.shape[:2]
gt = cv2.imread(gt_p, 0); gt = cv2.resize(gt, (w, h), interpolation=cv2.INTER_NEAREST) > 127
p1 = A.proba(model['rf1'], F.astype(np.float32), v)
p2 = A.proba(model['rf2'], np.concatenate([F.astype(np.float32), A.context(p1, v)], -1), v)
a = Namespace(max_aspect=4.0, seed=0)
def iou(e):
    m = np.zeros((h, w), np.uint8); CG.draw_e(m, e, 1, -1); m = m > 0
    return (m & gt).sum() / max((m | gt).sum(), 1)
# Method 3 alone: stage-1 map + rule pick
cg = CG.args_(["--data", ".", "--out", ".", "--spaces", "rf", "--rf-thrs", "0.5", "0.7", "0.85", "--max-aspect", "4", "--soft-gamma", "2"]); cg.blur |= 1
p1f = cv2.resize((p1 * 255).astype(np.uint8), (w, h)); CG.RF_PROB[0] = p1f
e1, _, _ = CG.segment(img, cg, CG.REFS['earth'][1:], np.random.default_rng(0))
p2f = cv2.resize((p2 * 255).astype(np.uint8), (w, h))
ells, X = A.candidate_pool(img, p2f, a)
pred = model['ranker'].predict(X); k = int(np.argmax(pred)); ef = ells[k]
print('M3 IoU', iou(e1), 'combined IoU', iou(ef), 'ncand', len(ells), 'pred', pred[k])
open('fig_1b_ious.txt','w').write(f"{iou(e1):.3f} {iou(ef):.3f} {len(ells)}\n")
cmap = lambda p: cv2.applyColorMap((p * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
def outline(im, mask, col, t=3):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, col, t)
P = []
P.append(img.copy())
a1 = cv2.resize(cmap(p1), (w, h)); CG.draw_e(a1, e1, (255, 255, 255), 3); P.append(a1)
P.append(cv2.resize(cmap(p2), (w, h)))
c = img.copy() // 2 + 60
for i in np.argsort(pred):
    col = (255, 255, 0)
    CG.draw_e(c, ells[i], col, 1)
CG.draw_e(c, ef, (0, 230, 255), 4); P.append(c)
f = img.copy(); m = np.zeros((h, w), np.uint8); CG.draw_e(m, ef, 1, -1)
ov = f.copy(); ov[m > 0] = (0.5 * ov[m > 0] + [0, 0, 120]).astype(np.uint8); f = ov
outline(f, gt, (0, 255, 0), 4); CG.draw_e(f, ef, (0, 230, 255), 3); P.append(f)
titles = ['(a) Hard/000134', f'(b) first map, M3 {iou(e1):.2f}', '(c) refined map',
          f'(d) {len(ells)} candidates', f'(e) chosen, IoU {iou(ef):.2f}']
W = 640; H = int(h * W / w); pad = 54
out = Image.new('RGB', (5 * W + 4 * 8, H + pad), 'white'); d = ImageDraw.Draw(out)
try: fnt = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 42)
except: fnt = ImageFont.load_default()
for i, (p, t) in enumerate(zip(P, titles)):
    im = Image.fromarray(cv2.cvtColor(cv2.resize(p, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    out.paste(im, (i * (W + 8), pad)); d.text((i * (W + 8) + 4, 2), t, fill='black', font=fnt)
out.save('fig_1b_steps.jpg', quality=90)
