"""What does the v8/v9 constraint say about (d50, sigma) of the public sands within each world? Prior = prior_final.csv."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.argv = ["x"]; import p01_post as P
pri = pd.read_csv("prior_final.csv").set_index("name").loc[P.NAMES]
rng = np.random.default_rng(3); N = 500000; sh = rng.normal(0, 0.06, (N, 1))
idio = np.sqrt(pri.logsd.values ** 2 - 0.06 ** 2)
d50 = pri.d50.values * 10 ** (sh + rng.normal(0, 1, (N, 7)) * idio); z = np.log10(d50 / pri.d50.values)
sig = np.clip(rng.normal(pri.sigma.values, 0.05, (N, 7)) + 0.2 * z, 0.1, 0.45)
f63 = np.clip(P.v8.loc[P.IDS, '0.063'].values * np.exp(rng.normal(0, 0.45, (N, 7))), 0.3, 12)
F2 = np.clip(P.v8.loc[P.IDS, '2'].values + rng.normal(0, 1, (N, 7)), 92, 100)
T = P.build(d50, sig, f63, F2, np.zeros((N, 7), bool))
dl = P.emd(T, P.v9.loc[P.IDS].values) - P.emd(T, P.v8.loc[P.IDS].values)
def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, q * c[-1])]
for ws in [(0,), (2, 5), (0, 2), (6,)]:
    w = norm.pdf(dl[:, list(ws)].sum(1), 0.51, 0.05)
    print("world", [P.NAMES[i] for i in ws], "ESS", int(w.sum() ** 2 / (w ** 2).sum()), "shared offset p50", round(float(wq(sh[:, 0], w, .5)), 3), "[", round(float(wq(sh[:, 0], w, .1)), 3), round(float(wq(sh[:, 0], w, .9)), 3), "]")
    for i in ws:
        print(f"   {P.NAMES[i]:7s} d50 {wq(d50[:, i], w, .1):.3f}/{wq(d50[:, i], w, .5):.3f}/{wq(d50[:, i], w, .9):.3f}  sigma {wq(sig[:, i], w, .1):.3f}/{wq(sig[:, i], w, .5):.3f}/{wq(sig[:, i], w, .9):.3f}"
              f"  F(0.2) {wq(T[:, i, 4], w, .5):.1f}  F(0.63) {wq(T[:, i, 5], w, .5):.1f}   (prior sigma {pri.sigma.iloc[i]:.3f})")
