"""Cellpose (cpsam) particle segmentation at two physical scales -> particle size statistics in mm."""
import os, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from PIL import Image
from cellpose import models
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = 4.0
SCALES = {"fine": 4.0, "coarse": 1.0}   # px/mm used for segmentation
D = [1, 2, 4, 6.3, 10, 20, 40, 63]       # size thresholds (mm) on particle minor axis

def particles(model, img, ppm):
    im = Image.open(img); w, h = im.size; s = ppm / BASE
    a = np.asarray(im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS))
    hh, ww = a.shape[:2]; a = a[int(hh * .08):int(hh * .92), int(ww * .08):int(ww * .92)]
    masks = model.eval(a, diameter=None, batch_size=16)[0]
    props = [(p.area / ppm ** 2, p.axis_minor_length / ppm, p.axis_major_length / ppm,
              int(p.bbox[0] == 0 or p.bbox[1] == 0 or p.bbox[2] == masks.shape[0] or p.bbox[3] == masks.shape[1]))
             for p in regionprops(masks)]
    P = pd.DataFrame(props, columns=["area", "minor", "major", "edge"])
    return P, a.shape[0] * a.shape[1] / ppm ** 2, a, masks

if __name__ == "__main__":
    idx = pd.read_csv(f"{ROOT}/cache/index.csv")
    model = models.CellposeModel(gpu=True)
    rows, allp = [], []
    os.makedirs(f"{ROOT}/cache/segvis", exist_ok=True)
    for k, r in idx.iterrows():
        f = {}
        for sn, ppm in SCALES.items():
            P, tot, a, masks = particles(model, r.img, ppm)
            P["scale"] = sn; P["img"] = r.img; allp.append(P)
            f[f"{sn}_n_per_dm2"] = len(P) / tot * 1e4
            f[f"{sn}_cover"] = P.area.sum() / tot
            for d in D:
                big = P[P.minor > d]
                f[f"{sn}_cov_gt{d}"] = big.area.sum() / tot                                       # area fraction
                f[f"{sn}_vol_gt{d}"] = (big.area * big.minor).sum() / max((P.area * P.minor).sum(), 1e-9)  # volume share among particles
            f[f"{sn}_minor_med_aw"] = np.average(P.minor, weights=P.area) if len(P) else 0
            if k % 12 == 0 or r.split == "test":
                vis = a.copy(); vis[find_boundaries(masks)] = [255, 0, 0]
                Image.fromarray(vis).save(f"{ROOT}/cache/segvis/{r.split}_{r.sample_id}_{k}_{sn}.jpg", quality=80)
        rows.append(f); print(k, r.sample_id, {x: round(f[x], 3) for x in ["fine_cover", "fine_cov_gt2", "coarse_cov_gt20", "coarse_cov_gt63"]}, flush=True)
    out = pd.concat([idx, pd.DataFrame(rows)], axis=1)
    out.to_parquet(f"{ROOT}/cache/feat_seg.parquet"); pd.concat(allp).to_parquet(f"{ROOT}/cache/particles.parquet")
