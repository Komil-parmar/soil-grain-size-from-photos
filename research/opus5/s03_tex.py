"""Texture / granulometry features in pixel units (all images at 19.525 px/mm):
ACF widths, PSD band shares, normalised-LoG scale-space energy, grey-level opening/closing pattern spectra, sharpness stats.
SandSnap: centre window (<=512 px) of each degraded tile (tag hf and f75). Test sands: 512 px windows of the native
iPhone-16 photos (no extra blur) on a 4x3 grid.  Output tex_ss.parquet, tex_test.parquet"""
import sys, numpy as np, pandas as pd
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from multiprocessing import Pool
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
sys.path.insert(0, f"{R}/research/opus2"); from b01_blurstats import stats
LEV = [0.8, 0.7, 0.5, 0.35, 0.2]; LOGS = [1, 1.5, 2, 3, 4, 6, 8, 12]; RAD = [1, 2, 3, 4, 5, 6, 8, 10, 13]
DISK = {r: (np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= r + 0.01) for r in RAD}

def feats(g):
    g = g.astype(np.float32); o = {}
    hp = g - ndi.gaussian_filter(g, 20); hp /= hp.std() + 1e-6
    f = np.fft.rfft2(hp); ac = np.fft.irfft2(np.abs(f) ** 2, s=hp.shape); ac /= ac[0, 0]
    prof = (ac[0, :120] + ac[:120, 0]) / 2
    for L in LEV:
        i = np.argmax(prof < L); o[f"ac{L}"] = i - 1 + (prof[i - 1] - L) / (prof[i - 1] - prof[i]) if i > 0 else np.nan
    o["acmin"] = prof[:60].min(); o["acargmin"] = int(np.argmin(prof[:60]))
    n = 128; P = []; win = np.outer(np.hanning(n), np.hanning(n))
    for y in range(0, hp.shape[0] - n + 1, n // 2):
        for x in range(0, hp.shape[1] - n + 1, n // 2):
            P.append(np.abs(np.fft.fft2(hp[y:y + n, x:x + n] * win)) ** 2)
    P = np.fft.fftshift(np.mean(P, 0)); fy, fx = np.mgrid[-n // 2:n // 2, -n // 2:n // 2] / n; fr = np.hypot(fx, fy)
    E = [0.02, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.5]
    b = np.array([P[(fr >= lo) & (fr < hi)].mean() for lo, hi in zip(E[:-1], E[1:])]); b /= b.sum()
    for i, v in enumerate(b): o[f"psd{i}"] = np.log10(v)
    gn = (g - g.mean()) / (g.std() + 1e-6)
    le = np.array([np.mean((s ** 2 * ndi.gaussian_laplace(gn, s)) ** 2) for s in LOGS])
    for s, v in zip(LOGS, le): o[f"log{s}"] = np.log10(v + 1e-9)
    o["logpeak"] = 10 ** np.average(np.log10(LOGS), weights=le ** 2)
    # grey-level granulometry (opening = bright grains, closing = dark gaps), pattern spectrum in px radius
    gs = ndi.gaussian_filter(g, 0.5); SQ = lambda r: (2 * r + 1, 2 * r + 1)
    tot_o = gs.sum() - ndi.grey_opening(gs, size=SQ(RAD[-1])).sum()
    prev_o, prev_c = gs.sum(), gs.sum(); po, pc = [], []
    cl_end = ndi.grey_closing(gs, size=SQ(RAD[-1])).sum() - gs.sum()
    for r in RAD:
        so = ndi.grey_opening(gs, size=SQ(r)).sum(); sc = ndi.grey_closing(gs, size=SQ(r)).sum()
        po.append((prev_o - so)); pc.append((sc - prev_c)); prev_o, prev_c = so, sc
    po = np.array(po) / (tot_o + 1e-6); pc = np.array(pc) / (cl_end + 1e-6)
    cpo, cpc = np.cumsum(po), np.cumsum(pc)
    for r, v, w in zip(RAD, cpo, cpc): o[f"op{r}"] = v; o[f"cl{r}"] = w
    o["op_med"] = float(np.interp(0.5, cpo, RAD)); o["cl_med"] = float(np.interp(0.5, cpc, RAD))
    st = stats(g); o.update({k: st[k] for k in ["r90", "r99", "hf", "mf"]})
    o["gstd"] = g.std(); o["gmean"] = g.mean()
    return o

def centre(a, n=512):
    h, w = a.shape; n = min(n, h, w); y, x = (h - n) // 2, (w - n) // 2; return a[y:y + n, x:x + n]

def ss_work(a):
    tid, tag = a
    g = np.asarray(Image.open(f"{O5}/deg/{tid}_{tag}.png").convert("L"), np.float32)
    return dict(tid=tid, tag=tag, **feats(centre(g)))

def test_work(r):
    im = np.asarray(ImageOps.exif_transpose(Image.open(r["path"])).convert("L"), np.float32); h, w = im.shape; o = []
    for cx in (0.25, 0.42, 0.58, 0.75):
        for cy in (0.3, 0.5, 0.7):
            x, y = int(cx * w), int(cy * h); o.append(dict(sample_id=r["sample_id"], img=r["img"], win=f"{cx}_{cy}", **feats(im[y - 256:y + 256, x - 256:x + 256])))
    return o

if __name__ == "__main__":
    T = pd.read_parquet(f"{O5}/tiles.parquet")
    with Pool(5) as p:
        S = p.map(ss_work, [(t, g) for t in T.tid for g in ("hf",)], chunksize=8)
        pd.DataFrame(S).to_parquet(f"{O5}/tex_ss.parquet"); print("ss done", flush=True)
        idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
        Q = p.map(test_work, idx.to_dict("records"))
    pd.DataFrame([x for q in Q for x in q]).to_parquet(f"{O5}/tex_test.parquet"); print("test done")
