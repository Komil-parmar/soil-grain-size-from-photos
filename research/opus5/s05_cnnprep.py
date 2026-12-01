"""Scale-augmented degraded copies of every tile for the CNN: target px/mm = 19.525*f, f in F; per-tile blur sig_hf, JPEG q92.
Grey uint8 arrays in research/opus5/cnn/scale_<f>.npz (key = tid). Label in px = d50_mm * 19.525 * f."""
import io, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from multiprocessing import Pool
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
F = [0.7, 0.8, 0.9, 1.1, 1.25, 1.4]   # f=1.0 uses the deg/*_hf.png tiles directly

def work(r):
    im = Image.open(f"{R}/{r['path']}").convert("L"); out = {}
    for f in F:
        z = (1 / r["mm_px"]) / (19.525 * f)
        if z < 0.97: continue
        a = np.asarray(im.resize((round(im.width / z), round(im.height / z)), Image.LANCZOS) if abs(z - 1) > 0.01 else im, np.float32)
        a = ndi.gaussian_filter(a, r["sig_hf"]) if r["sig_hf"] > 0 else a
        b = io.BytesIO(); Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=92)
        out[f] = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("L"))
    return r["tid"], out

if __name__ == "__main__":
    T = pd.read_parquet(f"{O5}/tiles.parquet")
    with Pool(4) as p: res = p.map(work, T[["tid", "path", "mm_px", "sig_hf"]].to_dict("records"), chunksize=8)
    for f in F:
        np.savez(f"{O5}/cnn/scale_{f}.npz", **{t: o[f] for t, o in res if f in o}); print(f, sum(f in o for _, o in res))
    np.savez(f"{O5}/cnn/scale_1.0.npz", **{t: np.asarray(Image.open(f"{O5}/deg/{t}_hf.png").convert("L")) for t in T.tid})
