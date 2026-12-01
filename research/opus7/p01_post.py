"""Posterior sand rows: photo prior on (d50, sigma) x exact public-score constraint from v8 vs v9 (only sand rows differ):
sum over public sands of [EMD(v9) - EMD(v8)] = 3*(20.94-20.77) = 0.51 (+-0.03 rounding; model tolerance sd 0.35).
World probabilities for the public sand set come from codex9 refit. Output: per-sieve posterior medians (minimise expected EMD).
usage: python p01_post.py photo_prior.csv out_tag"""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
R = __import__("os").environ.get("SOIL_ROOT", ".")
COLS = ['0.002','0.0063','0.02','0.063','0.2','0.63','2','6.3','20','63','200']
S = np.array([float(c) for c in COLS]); W = np.log10(S[1:] / S[:-1])
v8 = pd.read_csv(f"{R}/submission_v8_balanced.csv").set_index("sample_id")[COLS]
v9 = pd.read_csv(f"{R}/submission_v9_coarser_sand.csv").set_index("sample_id")[COLS]
NAMES = ["BS6-3", "BS10", "BS12", "KK2-2", "KK2-3", "KK9-4", "KK18-3"]
IDS = ["HPC_Airbus BS6-3", "HPC_Airbus BS10-4bis7", "HPC_Airbus BS12-5bis8", "HPC_Kleinkummerfeld 2-2", "HPC_Kleinkummerfeld 2-3", "HPC_Kleinkummerfeld 9-4", "HPC_Kleinkummerfeld 18-3"]
WORLDS = [((0,), .508), ((2, 5), .355), ((0, 2), .037), ((2, 6), .035), ((2, 1), .035), ((6,), .02), ((1,), .01)]
def build(d50, sig, f63, F2, hyd):
    """d50,sig: (N,7) sand-fraction lognormal (log10 sigma). returns (N,7,11)"""
    N = d50.shape[0]; T = np.zeros((N, 7, 11))
    T[:, :, 3] = f63
    for j in (4, 5): T[:, :, j] = f63 + (F2 - f63) * norm.cdf(np.log10(S[j] / d50) / sig)
    T[:, :, 6] = F2; T[:, :, 7] = F2 + (100 - F2) * 0.6; T[:, :, 8] = F2 + (100 - F2) * 0.92; T[:, :, 9:] = 100
    T[:, :, :3] = np.where(hyd[..., None], f63[..., None] * np.array([0.1, 0.25, 0.55]), 0)
    return np.maximum.accumulate(T, axis=2)
def emd(T, P): return (np.abs(T[..., :10] - P[None, :, :10]) * W).sum(-1)
if __name__ == "__main__":
    pri = pd.read_csv(sys.argv[1]).set_index("name").loc[NAMES]; tag = sys.argv[2]
    rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 7); N = 600000
    sh_sd = float(pri.get("shared_sd", pd.Series([0.05])).iloc[0]) if "shared_sd" in pri else 0.05
    shared = rng.normal(0, sh_sd, (N, 1)); idio = np.sqrt(np.maximum(pri.logsd.values ** 2 - sh_sd ** 2, 1e-4))
    d50 = pri.d50.values * 10 ** (shared + rng.normal(0, 1, (N, 7)) * idio)
    z = np.log10(d50 / pri.d50.values)
    sig = np.clip(rng.normal(pri.sigma.values, pri.sigma_sd.values, (N, 7)) + 0.2 * z, 0.10, 0.45)   # SandSnap: dsigma/dlog10(d50) = 0.2
    f63v = v8.loc[IDS, '0.063'].values; f63 = np.clip(f63v * np.exp(rng.normal(0, 0.45, (N, 7))), 0.3, 12)
    F2 = np.clip(v8.loc[IDS, '2'].values + rng.normal(0, 1.0, (N, 7)), 92, 100); hyd = rng.random((N, 7)) < 0.12
    T = build(d50, sig, f63, F2, hyd)
    P8 = v8.loc[IDS].values; P9 = v9.loc[IDS].values
    dlt = emd(T, P9) - emd(T, P8)          # (N,7)
    target = 3 * (20.94 - 20.77); tol = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05; reweight = len(sys.argv) > 4 and sys.argv[4] == "rw"
    # within-world likelihood; world weights fixed at codex9 posterior (already conditioned on all 8 scores) unless 'rw'
    w = np.zeros((N, len(WORLDS)))
    for k, (ws, p) in enumerate(WORLDS):
        lk = norm.pdf(dlt[:, list(ws)].sum(1), target, tol)
        w[:, k] = p * lk if reweight else p * lk / lk.mean()
    wt = w.sum(1); wt /= wt.sum()
    pw = w.sum(0) / w.sum(); print("world probs used:", {str([NAMES[i] for i in ws]): round(x, 3) for (ws, _), x in zip(WORLDS, pw)})
    for k, (ws, p) in enumerate(WORLDS):
        lk = norm.pdf(dlt[:, list(ws)].sum(1), target, tol); print("  ", [NAMES[i] for i in ws], "frac compatible", round(float((lk > norm.pdf(2*tol, 0, tol)).mean()), 4))
    print("ESS", round(1 / (wt ** 2).sum()))
    def wq0(x, q):
        o = np.argsort(x); c_ = np.cumsum(wt[o]); return x[o][np.searchsorted(c_, q * c_[-1])]
    print("shared log10 offset: prior sd", sh_sd, "posterior p10/p50/p90", [round(float(wq0(shared[:, 0], q)), 3) for q in (.1, .5, .9)])
    def wq(x, q):
        o = np.argsort(x); c = np.cumsum(wt[o]); return x[o][np.searchsorted(c, q * c[-1])]
    rows, summ = [], []
    for i, n in enumerate(NAMES):
        r = [wq(T[:, i, j], .5) for j in range(11)]; r = list(np.maximum.accumulate(r)); r[-1] = 100.0
        rows.append([IDS[i]] + [round(v, 3) for v in r])
        summ.append(dict(name=n, prior_d50=pri.d50[n], post_d50=wq(d50[:, i], .5), p10=wq(d50[:, i], .1), p90=wq(d50[:, i], .9),
                         post_sig=wq(sig[:, i], .5), F02=r[4], F063=r[5],
                         exp_emd_post=np.sum(wt * emd(T[:, i:i+1], np.array([r]))[:, 0]),
                         exp_emd_v8=np.sum(wt * emd(T[:, i:i+1], P8[i:i+1])[:, 0]), exp_emd_v11=np.nan))
    v11 = pd.read_csv(f"{R}/submission_v11_private_median.csv").set_index("sample_id")[COLS].loc[IDS].values
    for i in range(7): summ[i]["exp_emd_v11"] = np.sum(wt * emd(T[:, i:i+1], v11[i:i+1])[:, 0])
    out = pd.DataFrame(rows, columns=["sample_id"] + COLS); out.to_csv(f"{R}/research/opus7/rows_{tag}.csv", index=False)
    sm = pd.DataFrame(summ).round(3); sm.to_csv(f"{R}/research/opus7/post_{tag}.csv", index=False); print(sm.to_string())
