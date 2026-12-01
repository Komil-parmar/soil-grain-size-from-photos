"""Visual panel: 4 mm native crops of the 7 test sands vs SandSnap test-regime (hf) tiles of known d50. x4 upsampled."""
import numpy as np, pandas as pd
from PIL import Image, ImageOps, ImageDraw
R = __import__("os").environ.get("SOIL_ROOT", ".")
idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
S = 78; Z = 4; rows = []
def lab(a, t):
    im = Image.fromarray(a).resize((S*Z, S*Z), Image.LANCZOS); d = ImageDraw.Draw(im); d.rectangle((0,0,S*Z,14), fill=(0,0,0)); d.text((2,1), t, fill=(255,255,0)); return np.asarray(im)
for sid, g in idx.groupby("sample_id"):
    row = []
    for r in list(g.itertuples())[:3]:
        im = ImageOps.exif_transpose(Image.open(r.path)).convert("RGB"); w, h = im.size
        for (cx, cy) in [(0.4, 0.45), (0.6, 0.55)]:
            x, y = int(cx*w), int(cy*h); row.append(lab(np.asarray(im.crop((x, y, x+S, y+S))), sid.replace("HPC_","")[:22]))
    rows.append(np.hstack(row[:6]))
T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet")
for target in [0.17, 0.23, 0.28, 0.33, 0.39, 0.45, 0.6]:
    s = T.groupby("sample").d50.first(); si = (s - target).abs().sort_values().index[:2]; row = []
    for k in si:
        g = T[T["sample"] == k]
        for r in list(g.itertuples())[:3]:
            a = np.asarray(Image.open(f"{R}/research/opus5/deg/{r.tid}_hf.png").convert("RGB")); row.append(lab(a[200:200+S, 200:200+S], f"SS d50={r.d50:.3f} {r.site[:10]}"))
    rows.append(np.hstack(row[:6]))
Image.fromarray(np.vstack(rows)).save(f"{R}/research/opus7/vis/panel_test_vs_ss.jpg", quality=88)
