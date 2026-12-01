"""OOD diagnostic: how much do the CNN's test-sand predictions move if the native iPhone photos are blurred to
SandSnap-like softness (extra Gaussian 0.25 / 0.5 px)? A large move = the CNN reads sharpness, not size."""
import sys, numpy as np, pandas as pd, torch
from PIL import Image, ImageOps
from scipy import ndimage as ndi
sys.argv = [sys.argv[0], "5", "1", sys.argv[1] if len(sys.argv) > 1 else "c"]
import s06_cnn as C
TAG = sys.argv[3]
idx = pd.read_csv(f"{C.R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
nets = []
for k in range(5):
    n = C.Net().to(C.DEV); n.load_state_dict(torch.load(f"{C.O5}/cnn/{TAG}_fold{k}.pt")); nets.append(n.eval())
rows = []
for r in idx.itertuples():
    a = np.asarray(ImageOps.exif_transpose(Image.open(r.path)).convert("L"), np.float32); h, w = a.shape
    a = a[int(.3 * h):int(.7 * h), int(.3 * w):int(.7 * w)]
    for s in [0, 0.25, 0.5]:
        b = ndi.gaussian_filter(a, s) if s else a
        p = np.mean([C.predict_img(n, b, stride=128)[:, 0].mean() for n in nets])
        rows.append(dict(sample_id=r.sample_id[4:], img=r.img, blur=s, d50=10 ** p / 19.525))
D = pd.DataFrame(rows); print(D.pivot_table(index="sample_id", columns="blur", values="d50", aggfunc="median").round(3).to_string())
D.to_csv(f"{C.O5}/cnn_blurdiag_{TAG}.csv", index=False)
