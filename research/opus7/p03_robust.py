"""Robustness: posterior under several prior variants (sorting rule, shared size offset, fines), each conditioned on the v8/v9
public-score constraint with codex9 world weights. Every candidate row set is scored under every variant (expected EMD per sand)."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.argv = ["x"]; import p01_post as P
R = P.R; base = pd.read_csv("prior_final.csv").set_index("name").loc[P.NAMES]
S_O = np.array([.238, .136, .146, .172, .146, .181, .204])     # opus5 O spread s, order of P.NAMES
def sample(sig_mu, sig_sd, shift=0.0, sh_sd=0.06, fines_mult=1.0, seed=0, N=500000):
    rng = np.random.default_rng(seed); sh = rng.normal(shift, sh_sd, (N, 1)); idio = np.sqrt(base.logsd.values ** 2 - 0.06 ** 2)
    d50 = base.d50.values * 10 ** (sh + rng.normal(0, 1, (N, 7)) * idio); z = np.log10(d50 / base.d50.values)
    sig = np.clip(rng.normal(sig_mu, sig_sd, (N, 7)) + 0.2 * z, 0.1, 0.45)
    f63 = np.clip(fines_mult * P.v8.loc[P.IDS, '0.063'].values * np.exp(rng.normal(0, 0.45, (N, 7))), 0.3, 15)
    F2 = np.clip(P.v8.loc[P.IDS, '2'].values + rng.normal(0, 1, (N, 7)), 92, 100); hyd = rng.random((N, 7)) < 0.12
    T = P.build(d50, sig, f63, F2, hyd)
    dl = P.emd(T, P.v9.loc[P.IDS].values) - P.emd(T, P.v8.loc[P.IDS].values); w = np.zeros(N)
    for ws, p in P.WORLDS:
        lk = norm.pdf(dl[:, list(ws)].sum(1), 0.51, 0.05); w += p * lk / lk.mean()
    return T, w / w.sum()
def medrows(T, w):
    out = np.zeros((7, 11))
    for i in range(7):
        for j in range(11):
            o = np.argsort(T[:, i, j]); c = np.cumsum(w[o]); out[i, j] = T[o, i, j][np.searchsorted(c, 0.5)]
    out = np.maximum.accumulate(out, 1); out[:, -1] = 100; return out
V = {"final(shrunk s)": dict(sig_mu=base.sigma.values, sig_sd=0.05),
     "opus5 rule": dict(sig_mu=np.maximum(0.2, S_O + 0.03), sig_sd=0.064),
     "flat 0.25": dict(sig_mu=np.full(7, 0.25), sig_sd=0.05),
     "narrow s": dict(sig_mu=S_O + 0.0, sig_sd=0.04),
     "coarser x1.1": dict(sig_mu=base.sigma.values, sig_sd=0.05, shift=0.04),
     "finer x0.9": dict(sig_mu=base.sigma.values, sig_sd=0.05, shift=-0.045),
     "fines x1.6": dict(sig_mu=base.sigma.values, sig_sd=0.05, fines_mult=1.6)}
post = {k: sample(**v, seed=i) for i, (k, v) in enumerate(V.items())}
cands = {k: medrows(*post[k]) for k in V}
cands["v8"] = P.v8.loc[P.IDS].values; cands["v11"] = pd.read_csv(f"{R}/submission_v11_private_median.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values
# mixture candidate: median under the pooled posterior of all variants (equal weights)
TT = np.concatenate([post[k][0][::4] for k in V]); WW = np.concatenate([post[k][1][::4] for k in V]); cands["pooled"] = medrows(TT, WW / WW.sum())
res = []
for vk, (T, w) in post.items():
    for ck, rows in cands.items():
        e = (w[:, None] * P.emd(T, rows)).sum(0); res.append(dict(variant=vk, cand=ck, mean=e.mean(), **dict(zip(P.NAMES, e.round(2)))))
res = pd.DataFrame(res); piv = res.pivot(index="cand", columns="variant", values="mean").round(2); piv["avg"] = piv.mean(1).round(2); piv["max"] = piv.max(1)
print(piv.sort_values("avg").to_string()); res.to_csv("robust_scores.csv", index=False)
for k in ["pooled", "final(shrunk s)"]:
    print(k); print(pd.DataFrame(cands[k], index=P.NAMES, columns=P.COLS).round(2).to_string())
pd.DataFrame(cands["pooled"], columns=P.COLS).assign(sample_id=P.IDS)[["sample_id"] + P.COLS].round(3).to_csv("rows_pooled.csv", index=False)
