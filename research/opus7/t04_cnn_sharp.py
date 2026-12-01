"""Opus5 CNN (tag c) re-applied out-of-fold to SandSnap tiles in the test-like sharp regime (f45: fixed 0.45 px blur; edge-sigma
median 0.59 px vs test 0.49-0.62) and the original hf regime (0.75 px), plus test photos with added blur 0..1.0 px."""
import os, sys, numpy as np, pandas as pd, torch
os.environ["NOIM"] = "1"; sys.argv = ["x", "5", "20", "c"]
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"; sys.path.insert(0, O5)
import s06_cnn as C
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from sklearn.model_selection import GroupKFold
T = C.T; us = np.array(sorted(T["sample"].unique()))
nets = []
for k in range(5):
    n = C.Net().to("cuda"); n.load_state_dict(torch.load(f"{O5}/cnn/c_fold{k}.pt", map_location="cuda")); nets.append(n.eval())
rows = []
for k, (tri, vai) in enumerate(GroupKFold(5).split(us, groups=us)):
    vas = set(us[vai])
    for t in T.index[T["sample"].isin(vas)]:
        for tag in ["hf", "f45"]:
            a = np.asarray(Image.open(f"{O5}/deg/{t}_{tag}.png").convert("L"), np.float32)
            o = C.predict_img(nets[k], a); rows.append(dict(tid=t, sample=T["sample"][t], tag=tag, fold=k, ld50px=o[:, 0].mean()))
pd.DataFrame(rows).to_csv(f"{R}/research/opus7/cnn_c_oof_hf_f45.csv", index=False); print("oof done", flush=True)
idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
TR = []
for r in idx.itertuples():
    a0 = np.asarray(ImageOps.exif_transpose(Image.open(r.path)).convert("L"), np.float32); h, w = a0.shape
    a0 = a0[int(.2 * h):int(.8 * h), int(.18 * w):int(.82 * w)]
    for add in [0, 0.3, 0.5, 0.7, 1.0]:
        a = ndi.gaussian_filter(a0, add) if add else a0
        for k in range(5):
            o = C.predict_img(nets[k], a, stride=128); TR.append(dict(img=r.img, sample_id=r.sample_id, add=add, fold=k, ld50px=o[:, 0].mean(), ld50px_med=np.median(o[:, 0])))
    print(r.sample_id, flush=True)
pd.DataFrame(TR).to_csv(f"{R}/research/opus7/cnn_c_test_blur.csv", index=False); print("done")
