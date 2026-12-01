"""Final sand posterior with the lab-reporting model made explicit.
True curve: sand-fraction lognormal (TRUE log10 width sigma) between F(0.063) and F(2).
Reported curve: with prob p_interp the lab sieves at 0.063/0.125/0.25/0.5/1/2 mm (DIN 18123) and reports F(0.2), F(0.63) by
linear-in-log interpolation (fable7 audit); otherwise exact values. The v8/v9 public constraint acts on REPORTED values.
Priors on TRUE width come from SandSnap-calibrated O spread (SandSnap uses dense sieve stacks: near-true widths) shrunk
half-way to a glacial true-width prior 0.19 (H616's 0.20 band fit is a reported width, so it is discounted).
usage: python p04_final.py [p_interp]"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
PI = float(sys.argv[1]) if len(sys.argv) > 1 else 0.65
sys.argv = ["x"]; import p01_post as P
S = P.S; R = P.R
base = pd.read_csv("prior_final.csv").set_index("name").loc[P.NAMES]
S_O = np.array([.238, .136, .146, .172, .146, .181, .204])
HET = np.array([0, 0, 0, 0, 0, 0.06, 0])                         # KK9-4 per-photo spread (log10)
def true_sig_mu(glacial=0.19, wcue=0.5): return np.sqrt((wcue * (S_O + 0.03) + (1 - wcue) * glacial) ** 2 + HET ** 2)
def build(d50, sig, f63, F2, hyd, interp):
    N = d50.shape[0]; T = np.zeros((N, 7, 11))
    cdf = lambda d: f63 + (F2 - f63) * norm.cdf(np.log10(d / d50) / sig)
    li = lambda x, a, b: cdf(a) + (cdf(b) - cdf(a)) * np.log(x / a) / np.log(b / a)
    T[:, :, 3] = f63
    T[:, :, 4] = np.where(interp, li(0.2, 0.125, 0.25), cdf(0.2)); T[:, :, 5] = np.where(interp, li(0.63, 0.5, 1.0), cdf(0.63))
    T[:, :, 6] = F2; T[:, :, 7] = F2 + (100 - F2) * 0.6; T[:, :, 8] = F2 + (100 - F2) * 0.92; T[:, :, 9:] = 100
    T[:, :, :3] = np.where(hyd[..., None], f63[..., None] * np.array([0.1, 0.25, 0.55]), 0)
    return np.maximum.accumulate(T, axis=2)
def sample(sig_mu, sig_sd=0.05, shift=0.0, pint=PI, fines_mult=1.0, seed=0, N=500000):
    rng = np.random.default_rng(seed); sh = rng.normal(shift, 0.06, (N, 1)); idio = np.sqrt(base.logsd.values ** 2 - 0.06 ** 2)
    d50 = base.d50.values * 10 ** (sh + rng.normal(0, 1, (N, 7)) * idio); z = np.log10(d50 / base.d50.values)
    sig = np.clip(rng.normal(sig_mu, sig_sd, (N, 7)) + 0.2 * z, 0.08, 0.45)
    f63 = np.clip(fines_mult * P.v8.loc[P.IDS, '0.063'].values * np.exp(rng.normal(0, 0.45, (N, 7))), 0.3, 15)
    F2 = np.clip(P.v8.loc[P.IDS, '2'].values + rng.normal(0, 1, (N, 7)), 92, 100); hyd = rng.random((N, 7)) < 0.12
    interp = np.broadcast_to(rng.random((N, 1)) < pint, (N, 7))     # one lab for all sands
    T = build(d50, sig, f63, F2, hyd, interp)
    dl = P.emd(T, P.v9.loc[P.IDS].values) - P.emd(T, P.v8.loc[P.IDS].values); w = np.zeros(N)
    for ws, p in P.WORLDS:
        lk = norm.pdf(dl[:, list(ws)].sum(1), 0.51, 0.05); w += p * lk / lk.mean()
    return dict(T=T, w=w / w.sum(), d50=d50, sig=sig, interp=interp[:, 0], sh=sh[:, 0])
def wq(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.searchsorted(c, q * c[-1])]
def medrows(T, w):
    out = np.array([[wq(T[:, i, j], w, .5) for j in range(11)] for i in range(7)]); out = np.maximum.accumulate(out, 1); out[:, -1] = 100; return out
if __name__ == "__main__":
    V = {"main": dict(sig_mu=true_sig_mu()),
         "p_interp=1": dict(sig_mu=true_sig_mu(), pint=1.0), "p_interp=0": dict(sig_mu=true_sig_mu(), pint=0.0),
         "cue-only width (s+0.03)": dict(sig_mu=true_sig_mu(wcue=1.0)), "glacial 0.22 width": dict(sig_mu=true_sig_mu(0.22, 0.0)),
         "opus5 rule max(.2,s+.03)": dict(sig_mu=np.sqrt(np.maximum(0.2, S_O + 0.03) ** 2 + HET ** 2), sig_sd=0.064),
         "coarser x1.1": dict(sig_mu=true_sig_mu(), shift=0.04), "finer x0.9": dict(sig_mu=true_sig_mu(), shift=-0.045),
         "fines x1.6": dict(sig_mu=true_sig_mu(), fines_mult=1.6)}
    post = {k: sample(**v, seed=i + 11) for i, (k, v) in enumerate(V.items())}
    cands = {k: medrows(p["T"], p["w"]) for k, p in post.items()}
    TT = np.concatenate([p["T"][::5] for p in post.values()]); WW = np.concatenate([p["w"][::5] for p in post.values()]); cands["pooled"] = medrows(TT, WW / WW.sum())
    for nm, f in [("v8", "submission_v8_balanced.csv"), ("v11", "submission_v11_private_median.csv")]:
        cands[nm] = pd.read_csv(f"{R}/{f}").set_index("sample_id")[P.COLS].loc[P.IDS].values
    cands["v11_interp(me)"] = pd.read_csv(f"{R}/research/me/v11_interp.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values
    cands["opus7 interim"] = pd.read_csv("rows_final.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values
    res = []
    for vk, p in post.items():
        for ck, rows in cands.items():
            e = (p["w"][:, None] * P.emd(p["T"], rows)).sum(0); res.append(dict(variant=vk, cand=ck, mean=e.mean(), **dict(zip(P.NAMES, e.round(2)))))
    res = pd.DataFrame(res); res.to_csv("final_robust_scores.csv", index=False)
    piv = res.pivot(index="cand", columns="variant", values="mean").round(2); piv["avg"] = piv.mean(1).round(2); piv["max"] = piv.max(1)
    pd.set_option("display.width", 250); print(piv.sort_values("avg").to_string())
    m = post["main"]; summ = []
    for i, n in enumerate(P.NAMES):
        summ.append(dict(sand=n, d50=wq(m["d50"][:, i], m["w"], .5), d50_p10=wq(m["d50"][:, i], m["w"], .1), d50_p90=wq(m["d50"][:, i], m["w"], .9),
                         sig_true=wq(m["sig"][:, i], m["w"], .5), sig_p10=wq(m["sig"][:, i], m["w"], .1), sig_p90=wq(m["sig"][:, i], m["w"], .9),
                         F02_p10=wq(m["T"][:, i, 4], m["w"], .1), F02_p90=wq(m["T"][:, i, 4], m["w"], .9), F063_p10=wq(m["T"][:, i, 5], m["w"], .1), F063_p90=wq(m["T"][:, i, 5], m["w"], .9)))
    sm = pd.DataFrame(summ).round(3); print(sm.to_string()); sm.to_csv("final_summary.csv", index=False)
    print("P(interp | data)", round(float((m["w"] * m["interp"]).sum()), 3), " shared offset p10/50/90", [round(float(wq(m["sh"], m["w"], q)), 3) for q in (.1, .5, .9)])
    for k in ["pooled", "main"]:
        print(k); print(pd.DataFrame(cands[k], index=P.NAMES, columns=P.COLS).round(2).to_string())
    pd.DataFrame(cands["pooled"], columns=P.COLS).assign(sample_id=P.IDS)[["sample_id"] + P.COLS].round(2).to_csv("rows_final_pooled.csv", index=False)
    pd.DataFrame(cands["main"], columns=P.COLS).assign(sample_id=P.IDS)[["sample_id"] + P.COLS].round(2).to_csv("rows_final_main.csv", index=False)
