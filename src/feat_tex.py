"""Per-image colour + multi-scale texture features at a fixed physical resolution (8 px/mm)."""
import os, numpy as np, pandas as pd
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from concurrent.futures import ProcessPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPM = 4.0

def center(a, frac=0.7):
    h, w = a.shape[:2]; ch, cw = int(h * frac), int(w * frac)
    return a[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]

def feats(path):
    rgb = center(np.asarray(Image.open(path)).astype(np.float32) / 255.0)
    f = {}
    lab = rgb2lab(rgb[::2, ::2])
    for i, c in enumerate("Lab"):
        v = lab[..., i]; f[f"col_{c}_mean"] = v.mean(); f[f"col_{c}_std"] = v.std()
        f[f"col_{c}_p10"], f[f"col_{c}_p90"] = np.percentile(v, [10, 90])
    g = rgb.mean(2)
    g = (g - g.mean()) / (g.std() + 1e-6)          # contrast-normalised luminance
    # band-pass (DoG) energy spectrum over physical scales 0.125 .. 32 mm
    sig_mm = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
    prev = g; energies = []
    for s in sig_mm:
        cur = ndi.gaussian_filter(g, s * PPM / 2)
        energies.append(((prev - cur) ** 2).mean()); prev = cur
    e = np.array(energies); e = e / e.sum()
    for s, v in zip(sig_mm, e): f[f"dog_{s}"] = v
    f["dog_centroid"] = (np.log10(sig_mm) * e).sum()
    # gradient magnitude stats at a few scales
    for s in [0.25, 1, 4]:
        gm = ndi.gaussian_gradient_magnitude(g, s * PPM / 2)
        f[f"gm_{s}_mean"] = gm.mean(); f[f"gm_{s}_p90"] = np.percentile(gm, 90)
    # local-variance-based "smooth area" fractions (proxy for matrix vs stones)
    for s in [1, 4]:
        m = ndi.uniform_filter(g, int(s * PPM)); v = ndi.uniform_filter(g * g, int(s * PPM)) - m * m
        f[f"lv_{s}_lowfrac"] = (v < 0.1).mean(); f[f"lv_{s}_mean"] = v.mean()
    return f

if __name__ == "__main__":
    idx = pd.read_csv(os.path.join(ROOT, "cache", "index.csv"))
    with ProcessPoolExecutor(8) as ex:
        F = list(ex.map(feats, idx.img))
    out = pd.concat([idx, pd.DataFrame(F)], axis=1)
    out.to_parquet(os.path.join(ROOT, "cache", "feat_tex.parquet"))
    print(out.shape)
