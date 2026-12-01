"""Estimator-O segmentation on degraded SandSnap tiles, identical crop path to src/feat_hires.py / research/me/hires_dense.py:
117 px (6 mm at 19.525 px/mm) crops -> BICUBIC 600 px (100 px/mm) -> Cellpose cpsam (diameter=None) -> regionprops.
Non-overlapping crop grid on each tile; up to MAXC crops per sample spread round-robin over its tiles.
args: tag (hf|f75) MAXC.  Checkpoints per sample into research/opus5/seg_<tag>/."""
import os, sys, time, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from PIL import Image
from skimage.measure import regionprops
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
TAG = sys.argv[1]; MAXC = int(sys.argv[2]) if len(sys.argv) > 2 else 12; PASS = int(sys.argv[3]) if len(sys.argv) > 3 else 0
OLD = {"3Buxton","3Hatteras","3IndianaDunes","3JockeysRidge","3KittyHawk","3LaPorte","3PlymouthRock","3RodantheSwash","3Seabrook","3WellsBeach"}  # already segmented by opus2 (same settings): ss_particles_match.parquet
C, UP = 117, 100.0
from cellpose import models
model = models.CellposeModel(gpu=True)
T = pd.read_parquet(f"{O5}/tiles.parquet"); os.makedirs(f"{O5}/seg_{TAG}", exist_ok=True)
t0 = time.time()
S = T[~T.site.isin(OLD)].groupby("sample").d50.first()
pri = (S - 0.32).abs() + 0.5 * (S < 0.22)   # test-relevant range first
order = pri.sort_values().index
if TAG == 'f45': order = order[:26]   # GPU shared with other jobs: paired blur-sensitivity subset (test-relevant d50 first)
if PASS >= 1: order = order[:30]
for si in order:
    out = f"{O5}/seg_{TAG}/s{si:03d}_p{PASS}.parquet"
    if os.path.exists(out): continue
    g = T[T["sample"] == si]; crops = []
    per = []
    for r in g.itertuples():
        a = np.asarray(Image.open(f"{O5}/deg/{r.tid}_{TAG}.png").convert("RGB"))
        H, W = a.shape[:2]; nx, ny = W // C, H // C; ox, oy = (W - nx * C) // 2, (H - ny * C) // 2
        per.append([(r.tid, a[oy + j * C: oy + (j + 1) * C, ox + i * C: ox + (i + 1) * C], j * nx + i) for j in range(ny) for i in range(nx)])
    rng = np.random.default_rng(int(si)); [rng.shuffle(p) for p in per]
    k = 0
    allc = []
    while any(per):
        if per[k % len(per)]: allc.append(per[k % len(per)].pop())
        k += 1
    crops = allc[PASS * MAXC:(PASS + 1) * MAXC]
    if not crops: continue
    imgs = [np.asarray(Image.fromarray(c).resize((600, 600), Image.BICUBIC)) for _, c, _ in crops]
    masks = model.eval(imgs, diameter=None, batch_size=32)[0]
    P = []
    for (tid, _, ci), msk in zip(crops, masks):
        rp = regionprops(msk)
        P += [dict(tid=tid, crop=ci, area=p.area / UP ** 2, minor=p.axis_minor_length / UP, major=p.axis_major_length / UP, solidity=p.solidity) for p in rp]
        if not rp: P.append(dict(tid=tid, crop=ci, area=np.nan, minor=np.nan, major=np.nan, solidity=np.nan))
    D = pd.DataFrame(P).assign(sample=si); D.to_parquet(out)
    print(si, round(g.d50.iloc[0], 3), len(crops), "crops", D.area.notna().sum(), "grains", f"{time.time()-t0:.0f}s", flush=True)
print("done", time.time() - t0)
