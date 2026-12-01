"""Scale-space granulometry features (dense, no segmentation) for SandSnap tiles (hf and f45 blur regimes) and test sand photos.
For sigma on a geometric grid: bright-blob energy Eb = mean(relu(-s^2 LoG)), dark-pore energy Ed = mean(relu(s^2 LoG)), after
contrast normalisation (divide by global std). Also blob counts (local maxima of -s^2 LoG over x,y,s above a relative threshold)."""
import numpy as np, pandas as pd, sys
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from multiprocessing import Pool
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
SIG = 0.7 * 1.15 ** np.arange(18)   # 0.7 .. 7.4 px  (0.036 .. 0.38 mm at 19.525 px/mm)
def feats(g):
    g = g.astype(np.float32); g = (g - g.mean()) / (g.std() + 1e-3)
    L = np.stack([s * s * ndi.gaussian_laplace(g, s) for s in SIG])   # S,H,W
    Eb = np.maximum(-L, 0).mean((1, 2)); Ed = np.maximum(L, 0).mean((1, 2))
    # blobs: local maxima of -L in 3x3x3 neighbourhood, value > 0.6 * (95th pct of -L at that scale-max)
    B = -L; mx = ndi.maximum_filter(B, size=(3, 5, 5)); thr = 0.25 * np.quantile(B.max(0), 0.99)
    pk = (B == mx) & (B > thr); pk[:, :8] = 0; pk[:, -8:] = 0; pk[:, :, :8] = 0; pk[:, :, -8:] = 0
    si, ys, xs = np.nonzero(pk); r = np.sqrt(2) * SIG[si]
    area_px = (g.shape[0] - 16) * (g.shape[1] - 16)
    out = {f"eb{k}": v for k, v in enumerate(Eb)} | {f"ed{k}": v for k, v in enumerate(Ed)}
    out |= dict(nblob=len(r) / area_px, rb_med=np.median(r) if len(r) else np.nan, rb_a=np.sum(r ** 3) / np.sum(r ** 2) if len(r) else np.nan)
    return out
def crops(a, C=256):
    H, W = a.shape; ys = np.linspace(0, H - C, max(1, H // C)).astype(int); xs = np.linspace(0, W - C, max(1, W // C)).astype(int)
    return [a[y:y + C, x:x + C] for y in ys for x in xs]
def work_tile(args):
    tid, tag = args
    a = np.asarray(Image.open(f"{O5}/deg/{tid}_{tag}.png").convert("L"))
    F = pd.DataFrame([feats(c) for c in crops(a)]).mean().to_dict(); F |= dict(tid=tid, tag=tag); return F
def work_test(args):
    path, sid, img, add = args
    a = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("L")).astype(np.float32); h, w = a.shape
    a = a[int(.2 * h):int(.8 * h), int(.18 * w):int(.82 * w)]
    if add > 0: a = ndi.gaussian_filter(a, add)
    cs = crops(a)[::3]
    rows = [feats(c) | dict(sample_id=sid, img=img, add=add, crop=i) for i, c in enumerate(cs)]
    return rows
if __name__ == "__main__":
    T = pd.read_parquet(f"{O5}/tiles.parquet")
    with Pool(8) as p:
        rs = p.map(work_tile, [(t, g) for t in T.tid for g in ["hf", "f45"]], chunksize=4)
        pd.DataFrame(rs).to_parquet(f"{R}/research/opus7/ss_scalespace.parquet"); print("ss done", len(rs), flush=True)
        idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
        rt = p.map(work_test, [(r.path, r.sample_id, r.img, add) for r in idx.itertuples() for add in [0, 0.3, 0.5, 0.7, 1.0]])
        pd.DataFrame([x for r in rt for x in r]).to_parquet(f"{R}/research/opus7/test_scalespace.parquet"); print("test done", flush=True)
