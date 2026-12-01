"""Sand-scale particle measurement on test photos at native resolution (only possible for test: train photos
were released at ~4.6 px/mm). Crops of 15x15 mm, upsampled to 40 px/mm, segmented with Cellpose."""
import os, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from PIL import Image, ImageOps
from cellpose import models
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UP = 100.0; CROP_MM = 6; D = [0.063, 0.1, 0.2, 0.4, 0.63, 1, 2]
if __name__ == "__main__":
    idx = pd.read_csv(f"{ROOT}/cache/index.csv"); idx = idx[idx.split == "test"]
    model = models.CellposeModel(gpu=True); rows = []; allp = []
    os.makedirs(f"{ROOT}/cache/hiresvis", exist_ok=True)
    for k, r in idx.iterrows():
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); w, h = im.size
        s = int(r.ppm * CROP_MM); f = dict(img=r.img, sample_id=r.sample_id); P = []
        for j, (cx, cy) in enumerate([(a_, b_) for a_ in (.3, .5, .7) for b_ in (.35, .65)]):
            x, y = int(cx * w), int(cy * h)
            a = np.asarray(im.crop((x - s // 2, y - s // 2, x + s // 2, y + s // 2)).resize((int(CROP_MM * UP),) * 2, Image.BICUBIC))
            masks = model.eval(a, diameter=None, batch_size=16)[0]; allp.append(pd.DataFrame([(p.area / UP ** 2, p.axis_minor_length / UP) for p in regionprops(masks)], columns=["area", "minor"]).assign(sample_id=r.sample_id, img=r.img))
            P += [(p.area / UP ** 2, p.axis_minor_length / UP) for p in regionprops(masks)]
            if j == 0:
                vis = a.copy(); vis[find_boundaries(masks)] = [255, 0, 0]
                Image.fromarray(vis).save(f"{ROOT}/cache/hiresvis/{r.sample_id}_{k}.jpg", quality=80)
        P = pd.DataFrame(P, columns=["area", "minor"]); tot = 4 * CROP_MM ** 2
        tot = 6 * CROP_MM ** 2; f["hr_cover"] = P.area.sum() / tot; f["hr_n"] = len(P)
        for d in D: f[f"hr_cov_gt{d}"] = P[P.minor > d].area.sum() / tot
        rows.append(f); print(r.sample_id, {x: round(v, 3) for x, v in f.items() if x.startswith("hr_")}, flush=True)
    pd.DataFrame(rows).to_parquet(f"{ROOT}/cache/feat_hires.parquet"); pd.concat(allp).to_parquet(f"{ROOT}/cache/particles_hires.parquet")
