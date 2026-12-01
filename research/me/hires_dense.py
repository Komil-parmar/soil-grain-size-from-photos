"""Dense resampling of the calibrated sand estimator O: 30 native-resolution 6 mm crops per sand photo (vs 6 originally),
same Cellpose settings as src/feat_hires.py (bicubic to 100 px/mm). Writes research/me/particles_dense.parquet."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from PIL import Image, ImageOps
from cellpose import models
from skimage.measure import regionprops
R = __import__("os").environ.get("SOIL_ROOT", ".")
UP, CROP_MM = 100.0, 6
GX = np.linspace(0.18, 0.82, 6); GY = np.linspace(0.2, 0.8, 5)
idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
out = f"{R}/research/me/particles_dense.parquet"
done = pd.read_parquet(out) if os.path.exists(out) else pd.DataFrame()
model = models.CellposeModel(gpu=True)
for k, r in idx.iterrows():
    if len(done) and (done.img == r.img).any(): continue
    im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); w, h = im.size; s = int(r.ppm * CROP_MM); P = []
    for j, (cx, cy) in enumerate([(a, b) for a in GX for b in GY]):
        x, y = int(cx * w), int(cy * h)
        a = np.asarray(im.crop((x - s // 2, y - s // 2, x + s // 2, y + s // 2)).resize((int(CROP_MM * UP),) * 2, Image.BICUBIC))
        m = model.eval(a, diameter=None, batch_size=16)[0]
        P += [(p.area / UP ** 2, p.axis_minor_length / UP, j) for p in regionprops(m)]
    d = pd.DataFrame(P, columns=["area", "minor", "crop"]).assign(sample_id=r.sample_id, img=r.img)
    done = pd.concat([done, d]); done.to_parquet(out)
    print(r.sample_id, len(d), flush=True)
