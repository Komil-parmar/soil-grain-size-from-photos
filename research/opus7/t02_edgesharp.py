"""Content-light optical sharpness: Gaussian-edge sigma from max gradient / step height at strong edges.
For a blurred step of height h, max|grad| = h / (sqrt(2 pi) sigma). Compare test sand photos with SandSnap test-regime tiles."""
import numpy as np, pandas as pd, sys
from PIL import Image, ImageOps
from scipy import ndimage as ndi
R = __import__("os").environ.get("SOIL_ROOT", ".")
def edge_sigma(g, add=0.0):
    g = g.astype(np.float32)
    if add > 0: g = ndi.gaussian_filter(g, add)
    gx = ndi.correlate1d(g, [-0.5, 0, 0.5], 1); gy = ndi.correlate1d(g, [-0.5, 0, 0.5], 0); m = np.hypot(gx, gy)
    thr = np.quantile(m, 0.98); H, W = g.shape
    ys, xs = np.nonzero(m > thr); keep = (ys > 6) & (ys < H - 7) & (xs > 6) & (xs < W - 7); ys, xs = ys[keep], xs[keep]
    if len(ys) > 4000: s = np.random.default_rng(0).choice(len(ys), 4000, replace=False); ys, xs = ys[s], xs[s]
    ux, uy = gx[ys, xs] / m[ys, xs], gy[ys, xs] / m[ys, xs]; out = []
    for d in [3]:
        p1 = ndi.map_coordinates(g, [ys + d * uy, xs + d * ux], order=1); p0 = ndi.map_coordinates(g, [ys - d * uy, xs - d * ux], order=1)
        # local max along the profile (non-max suppression)
        q1 = ndi.map_coordinates(m, [ys + uy, xs + ux], order=1); q0 = ndi.map_coordinates(m, [ys - uy, xs - ux], order=1)
        ok = (m[ys, xs] >= q1) & (m[ys, xs] >= q0)
        h = p1 - p0; s = h / (np.sqrt(2 * np.pi) * m[ys, xs]); out = s[ok & (h > 0)]
    return float(np.median(out)), len(out)
if __name__ == "__main__":
    rows = []
    idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
    for r in idx.itertuples():
        a = np.asarray(ImageOps.exif_transpose(Image.open(r.path)).convert("L")); h, w = a.shape
        c = a[int(.3*h):int(.7*h), int(.3*w):int(.7*w)]
        for add in [0, 0.5, 1.0]:
            s, n = edge_sigma(c, add); rows.append(dict(src="test", id=r.sample_id, d50=np.nan, add=add, es=s, n=n))
    T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet")
    for si, g in T.groupby("sample"):
        for r in list(g.itertuples())[:4]:
            a = np.asarray(Image.open(f"{R}/research/opus5/deg/{r.tid}_hf.png").convert("L"))
            s, n = edge_sigma(a); rows.append(dict(src="ss_hf", id=si, d50=r.d50, add=0, es=s, n=n, site=r.site, sig_hf=r.sig_hf))
            a = np.asarray(Image.open(f"{R}/research/opus5/deg/{r.tid}_f45.png").convert("L"))
            s, n = edge_sigma(a); rows.append(dict(src="ss_f45", id=si, d50=r.d50, add=0, es=s, n=n, site=r.site, sig_hf=r.sig_hf))
    D = pd.DataFrame(rows); D.to_csv(f"{R}/research/opus7/edgesharp.csv", index=False)
    print(D[D.src == "test"].groupby(["id", "add"]).es.median().unstack().round(2))
    print(D[D.src != "test"].groupby("src").es.describe().round(2))
    ss = D[D.src == "ss_hf"].groupby("id").agg(es=("es", "median"), d50=("d50", "first"))
    print(ss.es.quantile([.05, .1, .25, .5, .75, .9]).round(2)); print("corr es~log d50", np.corrcoef(ss.es, np.log(ss.d50))[0, 1].round(2))
