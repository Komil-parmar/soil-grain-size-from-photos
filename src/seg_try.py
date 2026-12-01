import os, time, numpy as np, pandas as pd
from PIL import Image
from cellpose import models
from skimage.segmentation import find_boundaries
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
idx = pd.read_csv(f"{ROOT}/cache/index.csv")
m = models.CellposeModel(gpu=True)
pick = ["H372", "H616", "H183", "HPC_Muenster_BS6_9_0-10m", "HPC_Testfeld Lidl WHV", "HPC_Audorfring", "HPC_Kleinkummerfeld 2-2"]
tiles = []
for sid in pick:
    r = idx[idx.sample_id == sid].iloc[0]
    im = Image.open(r.img); w, h = im.size
    for ppm in [4, 1.5]:
        s = ppm / 8
        a = np.asarray(im.resize((int(w * s), int(h * s)), Image.LANCZOS))
        hh, ww = a.shape[:2]; a = a[int(hh*.1):int(hh*.9), int(ww*.1):int(ww*.9)]
        t = time.time(); masks, flows, styles = m.eval(a, diameter=None, batch_size=8)[:3]
        print(sid, ppm, a.shape, "n=", masks.max(), f"{time.time()-t:.1f}s", "cover=%.2f" % (masks > 0).mean())
        vis = a.copy(); vis[find_boundaries(masks)] = [255, 0, 0]
        tiles.append(Image.fromarray(vis).resize((600, int(600 * vis.shape[0] / vis.shape[1]))))
H = max(t.height for t in tiles)
sheet = Image.new("RGB", (600 * 2, H * len(pick)), "white")
for k, t in enumerate(tiles): sheet.paste(t, ((k % 2) * 600, (k // 2) * H))
sheet.save(f"{ROOT}/cache/seg_try.jpg", quality=85)
