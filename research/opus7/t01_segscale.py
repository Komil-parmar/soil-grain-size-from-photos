"""How much of a test sand crop does cpsam segment, as a function of upsampling? Saves overlays."""
import numpy as np, pandas as pd, time, warnings
warnings.filterwarnings("ignore")
from PIL import Image, ImageOps
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
from cellpose import models
R = __import__("os").environ.get("SOIL_ROOT", ".")
idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
m = models.CellposeModel(gpu=True)
C = 117
sel = idx.groupby("sample_id").head(1)
vis = []
for r in sel.itertuples():
    im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); w, h = im.size
    a = np.asarray(im.crop((int(.45*w), int(.45*h), int(.45*w)+C, int(.45*h)+C)))
    row = []
    for up in [2, 3, 5, 8]:
        t0 = time.time(); b = np.asarray(Image.fromarray(a).resize((C*up, C*up), Image.BICUBIC))
        msk = m.eval(b, diameter=None, batch_size=16)[0]
        rp = regionprops(msk); ppm = 19.525*up
        mn = np.array([p.axis_minor_length/ppm for p in rp]); ar = np.array([p.area for p in rp])/ppm**2
        cov = (msk > 0).mean()
        wmed = np.median(np.repeat(mn, np.maximum(1, (ar*1000).astype(int)))) if len(mn) else np.nan
        print(f"{r.sample_id[4:]:24s} up{up} n={len(rp):4d} cov={cov:.2f} minor_med={np.median(mn) if len(mn) else 0:.3f} areaw_med={wmed:.3f} {time.time()-t0:.1f}s", flush=True)
        o = np.asarray(Image.fromarray(a).resize((468, 468), Image.NEAREST)).copy()
        bd = np.asarray(Image.fromarray(find_boundaries(msk).astype(np.uint8)*255).resize((468, 468), Image.NEAREST)) > 0
        o[bd] = [255, 0, 0]; row.append(o)
    vis.append(np.hstack(row))
Image.fromarray(np.vstack(vis[:4])).save(f"{R}/research/opus7/vis/segscale_a.jpg", quality=85)
Image.fromarray(np.vstack(vis[4:])).save(f"{R}/research/opus7/vis/segscale_b.jpg", quality=85)
