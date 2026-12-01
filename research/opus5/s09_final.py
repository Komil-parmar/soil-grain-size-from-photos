"""Final per-sand d50 and sigma with 80 % intervals from the SandSnap-validated estimator O.
d50: O (per-photo a13 fit on the dense 30-crop native crops, median over photos) x validated bias correction.
     log-sd = sqrt(scatter^2 + se_bias^2 + blur^2 + meas^2 + domain^2).
sigma: calibration of O's fitted spread s against sieve sigma on SandSnap (several models, LOO), applied to test s."""
import sys, numpy as np, pandas as pd
from common5 import *
pd.set_option("display.width", 250)
Z80 = 1.2816
V = pd.read_csv(f"{O5}/O_samples_hf.csv", index_col=0)
V = V[V.O.notna() & (V.grains_per_crop >= 3)]
W = V[(V.d50 >= 0.25) & (V.d50 < 0.55)].copy()
lr = np.log10(W.O / W.d50)
bias = lr.mean(); scat = lr.std(); se = scat / np.sqrt(len(W))
print(f"validation set (gpc>=3, d50 .25-.55): n={len(W)}  bias(log10) {bias:+.4f} = x{10**bias:.3f}  scatter x{10**scat:.3f}  se {se:.4f}")
# robust alternative: median ratio
print(f"  median ratio {10**np.median(lr):.3f}; trimmed (10%) mean x{10**pd.Series(lr).clip(lr.quantile(.1), lr.quantile(.9)).mean():.3f}")
BLUR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0   # log10 bias shift if the 0.45 px variant is preferred (from s08)
CORR = -(bias + BLUR) / 2 if len(sys.argv) > 2 and sys.argv[2] == "half" else 0.0
# ---- sigma calibration
S = V[(V.sig > 0.03) & (V.d50 >= 0.22)].copy(); x, y = S.s.values, S.sig.values; n = len(S)
def loo(fn):
    e = [];  idx = np.arange(n)
    for i in idx:
        m = idx != i; e.append(fn(x[m], y[m], x[i]) - y[i])
    return np.sqrt(np.mean(np.square(e))), np.mean(e)
models = {
    "constant": lambda xs, ys, x0: ys.mean(),
    "additive": lambda xs, ys, x0: x0 + (ys - xs).mean(),
    "ratio": lambda xs, ys, x0: x0 * np.exp(np.log(ys / xs).mean()),
    "forward_lin": lambda xs, ys, x0: np.polyval(np.polyfit(xs, ys, 1), x0),
    "inverse_lin": lambda xs, ys, x0: (x0 - np.polyfit(ys, xs, 1)[1]) / np.polyfit(ys, xs, 1)[0],
}
print(f"\nsigma calibration n={n}: s range {x.min():.3f}-{x.max():.3f}, sieve sigma {y.min():.3f}-{y.max():.3f}, corr {np.corrcoef(x, y)[0,1]:.2f}")
print("  forward fit sig = %.3f s + %.3f ; inverse fit s = %.3f sig + %.3f" % (*np.polyfit(x, y, 1), *np.polyfit(y, x, 1)))
for k, f in models.items(): r, b = loo(f); print(f"  {k:12s} LOO rms {r:.4f} bias {b:+.4f}")
# ---- test
Pt = pd.read_parquet(f"{R}/research/me/particles_dense.parquet")
rows = []
dense = pd.read_csv(f"{R}/research/me/dense_fit.csv").set_index("soil")
for sid, g in Pt.groupby("sample_id"):
    ph = [ofit(gi.minor, gi.area) for _, gi in g.groupby("img")]
    mu = np.median([p[0] for p in ph]); s = np.median([p[1] for p in ph])
    lo, hi = [float(v) for v in dense.loc[sid[4:], "ci80"].strip("()").replace("np.float64(", "").replace(")", "").split(",")]
    meas = np.log10(hi / lo) / (2 * Z80)
    rows.append(dict(soil=sid[4:], O=K * 10 ** mu, s=s, meas=meas, photos=[round(K * 10 ** p[0], 3) for p in ph]))
Tt = pd.DataFrame(rows)
print(Tt.to_string())
pd.to_pickle(dict(bias=bias, scat=scat, se=se, nW=len(W), Tt=Tt, S=S), f"{O5}/final_state.pkl")
