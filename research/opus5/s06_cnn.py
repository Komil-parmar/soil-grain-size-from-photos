"""Small CNN regressor of log10(d50 in px) and sieve sigma from 128 px grey patches of degraded SandSnap tiles
(scale-augmented: tiles re-degraded at 19.525*f px/mm, label d50*19.525*f px). GroupKFold by sample -> out-of-fold
per-sample predictions at f=1 (test regime); fold models averaged on the native iPhone-16 test photos.
args: nfold epochs tag.  Outputs cnn_oof_<tag>.csv, cnn_test_<tag>.csv, cnn/<tag>_fold*.pt"""
import sys, time, functools, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image, ImageOps
from scipy import ndimage as ndi
from sklearn.model_selection import GroupKFold
R = __import__("os").environ.get("SOIL_ROOT", "."); O5 = f"{R}/research/opus5"
NF = int(sys.argv[1]) if len(sys.argv) > 1 else 5; EP = int(sys.argv[2]) if len(sys.argv) > 2 else 12; TAG = sys.argv[3] if len(sys.argv) > 3 else "a"
print = functools.partial(print, flush=True)
P = 128; DEV = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
SC = [0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4]
T = pd.read_parquet(f"{O5}/tiles.parquet").set_index("tid")
import os
IM = {} if os.environ.get("NOIM") else {f: dict(np.load(f"{O5}/cnn/scale_{f}.npz")) for f in SC}
pairs = [(t, f) for f in IM for t in IM[f] if min(IM[f][t].shape) >= P]
sig_ok = (T.sigma_sieve > 0.03) & (T.sigma_sieve < 0.45)

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        def blk(i, o, st): return nn.Sequential(nn.Conv2d(i, o, 3, st, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        s.f = nn.Sequential(blk(1, 32, 2), blk(32, 48, 2), blk(48, 64, 2), blk(64, 96, 2), blk(96, 128, 2))
        s.h = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, 2))
    def forward(s, x):
        z = s.f(x); z = torch.cat([z.mean((2, 3)), z.amax((2, 3))], 1); return s.h(z)

def patch(a, aug):
    H, W = a.shape; y = rng.integers(0, H - P + 1); x = rng.integers(0, W - P + 1); p = a[y:y + P, x:x + P]
    if aug:
        p = np.rot90(p, rng.integers(4)); p = p[:, ::-1] if rng.random() < .5 else p
    return np.ascontiguousarray(p, dtype=np.float32)

def gk(sig):
    r = int(np.ceil(3 * sig)); t = torch.arange(-r, r + 1, device=DEV, dtype=torch.float32); k = torch.exp(-t ** 2 / (2 * sig ** 2)); return k / k.sum()

def gblur(x, sig):
    k = gk(sig); r = len(k) // 2
    x = Fn.conv2d(Fn.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1)); return Fn.conv2d(Fn.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))

def gpu_aug(x):
    """x: B,1,P,P raw grey. contrast/brightness, sharpness invariance (unsharp mask or extra blur), per-patch standardisation"""
    B = x.shape[0]
    x = x * torch.empty(B, 1, 1, 1, device=DEV).uniform_(0.7, 1.3) + torch.empty(B, 1, 1, 1, device=DEV).uniform_(-20, 20)
    u = float(rng.random())
    if u < 0.4: x = x + float(rng.uniform(0.2, 1.2)) * (x - gblur(x, float(rng.uniform(0.7, 1.5))))
    elif u < 0.6: x = gblur(x, float(rng.uniform(0.25, 0.6)))
    return std(x)

def std(x):
    m = x.mean((2, 3), keepdim=True); s = x.std((2, 3), keepdim=True); return (x - m) / (s + 1e-3)

def batches(items, aug, bs=128):
    X, Y, S, M = [], [], [], []
    for t, f in items:
        X.append(patch(IM[f][t], aug)); Y.append(np.log10(T.d50[t] * 19.525 * f)); S.append(T.sigma_sieve[t]); M.append(float(sig_ok[t]))
        if len(X) == bs:
            yield [torch.tensor(np.array(v), dtype=torch.float32, device=DEV) for v in (X, Y, S, M)]; X, Y, S, M = [], [], [], []
    if X: yield [torch.tensor(np.array(v), dtype=torch.float32, device=DEV) for v in (X, Y, S, M)]

def predict_img(net, a, stride=96):
    H, W = a.shape; ps = [a[y:y + P, x:x + P] for y in range(0, H - P + 1, stride) for x in range(0, W - P + 1, stride)]
    ps = np.asarray(ps, np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(ps), 256):
            x = std(torch.tensor(ps[i:i + 256], device=DEV)[:, None])
            o = (net(x) + net(torch.flip(x, [3]))) / 2; out.append(o.cpu().numpy())
    return np.concatenate(out)

def train(tr_pairs):
    net = Net().to(DEV); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    steps = EP * (len(tr_pairs) // 128 + 1); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(EP):
        net.train(); items = list(tr_pairs); rng.shuffle(items); tl = []
        for x, y, s, m in batches(items, True):
            o = net(gpu_aug(x[:, None])); loss = Fn.smooth_l1_loss(o[:, 0], y, beta=0.05) + 0.5 * (m * Fn.smooth_l1_loss(o[:, 1], s, beta=0.05, reduction="none")).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl.append(loss.item())
        print(f"  ep{ep} loss {np.mean(tl):.4f} t={time.time()-t0:.0f}s", flush=True)
    return net.eval()

if __name__ == "__main__":
    t0 = time.time()
    samples = T["sample"]; us = np.array(sorted(samples.unique()))
    gkf = GroupKFold(NF); oof = []
    idx = pd.read_csv(f"{R}/cache/index.csv"); idx = idx[(idx.split == "test") & idx.sample_id.str.contains("Airbus|Kleinkummer")]
    test_imgs = {}
    for r in idx.itertuples():
        a = np.asarray(ImageOps.exif_transpose(Image.open(r.path)).convert("L")); h, w = a.shape
        test_imgs[r.img] = (r.sample_id, a[int(.2 * h):int(.8 * h), int(.18 * w):int(.82 * w)])
    TP = []
    print('data loaded', time.time() - t0)
    for k, (tri, vai) in enumerate(gkf.split(us, groups=us)):
        trs, vas = set(us[tri]), set(us[vai])
        trp = [(t, f) for t, f in pairs if T["sample"][t] in trs]
        net = train(trp); torch.save(net.state_dict(), f"{O5}/cnn/{TAG}_fold{k}.pt")
        for t in T.index[T["sample"].isin(vas)]:
            o = predict_img(net, IM[1.0][t]); oof.append(dict(tid=t, sample=T["sample"][t], ld50px=o[:, 0].mean(), sig=o[:, 1].mean(), n=len(o)))
        for im, (sid, a) in test_imgs.items():
            o = predict_img(net, a, stride=128); TP.append(dict(fold=k, img=im, sample_id=sid, ld50px=o[:, 0].mean(), ld50px_med=np.median(o[:, 0]), sig=o[:, 1].mean()))
        pd.DataFrame(oof).to_csv(f"{O5}/cnn_oof_{TAG}.csv", index=False); pd.DataFrame(TP).to_csv(f"{O5}/cnn_test_{TAG}.csv", index=False)
        print("fold", k, "done", f"{time.time()-t0:.0f}s", flush=True)
