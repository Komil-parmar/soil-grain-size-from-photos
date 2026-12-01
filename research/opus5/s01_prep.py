"""SandSnap (matched_all.csv, scale mm_px) -> iPhone-16 test regime: LANCZOS resample to 19.525 px/mm, Gaussian blur, JPEG q92.
Two blur variants per tile: 'hf' = per-tile sigma matching the iPhone-16 hf statistic (as in opus2 calibration),
'f75' = fixed sigma 0.75 px. Saves degraded PNGs to research/opus5/deg/ and tiles.parquet."""
import io, sys, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
sys.path.insert(0, f"{R}/research/opus2"); from b01_blurstats import stats
TGT, HF_T = 19.525, -2.383
SS = [0, 0.3, 0.5, 0.7, 0.9, 1.1]

def jpeg(a):
    b = io.BytesIO(); Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=92)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))

def blur(a, s):
    return np.stack([ndi.gaussian_filter(a[..., c], s) for c in range(3)], -1) if s > 0 else a

def work(r):
    try:
        im = Image.open(f"{R}/{r['path']}").convert("RGB"); z = r["z"]
        a0 = np.asarray(im.resize((round(im.width / z), round(im.height / z)), Image.LANCZOS) if abs(z - 1) > 0.01 else im, np.float32)
        g0 = a0.mean(-1); hf = np.array([stats(ndi.gaussian_filter(g0, s) if s else g0)["hf"] for s in SS])
        shf = 0.0 if hf[0] < HF_T else float(np.interp(-HF_T, -hf, SS))
        gx = ndi.sobel(g0, 1); gy = ndi.sobel(g0, 0)
        J = np.array([[np.mean(gx * gx), np.mean(gx * gy)], [np.mean(gx * gy), np.mean(gy * gy)]]); ev = np.linalg.eigvalsh(J)
        for tag, s in [("hf", shf), ("f75", 0.75)]:
            Image.fromarray(jpeg(blur(a0, s))).save(f"{O5}/deg/{r['tid']}_{tag}.png")
        return dict(tid=r["tid"], sig_hf=shf, hf0=hf[0], aniso=ev[1] / ev[0], W=a0.shape[1], H=a0.shape[0])
    except Exception as e:
        print("ERR", r["tid"], e, flush=True); return None

if __name__ == "__main__":
    m = pd.read_csv(f"{R}/ext/sandsnap/matched_all.csv")
    m = m[~m.base.str.contains(r"cf\.jpg$")].copy()
    m["path"] = m.path.str.replace("\\", "/")
    m["z"] = (1 / m.mm_px) / TGT
    m = m[m.z >= 0.97].copy()
    m["sample"] = m.groupby(["site", "d50"]).ngroup()
    m["photo"] = np.where(m.site.str.startswith("tiles"), m.base.str.extract(r"^(.*)_\d+\.jpg$")[0], m.base.str.extract(r"^(.*)_\d+c\.jpg$")[0])
    m["sigma_sieve"] = (np.log10(m.d84) - np.log10(m.d16)) / 2
    m = m.reset_index(drop=True); m["tid"] = [f"t{i:04d}" for i in range(len(m))]
    with Pool(8) as p: res = [x for x in p.map(work, m.to_dict("records"), chunksize=4) if x]
    T = m.merge(pd.DataFrame(res), on="tid")
    T.to_parquet(f"{O5}/tiles.parquet"); print(len(T), T["sample"].nunique())
    print(T.groupby("site")[["z", "sig_hf", "hf0", "aniso"]].median().round(2).to_string())
