"""Extension of p04: (a) sorting has a shared component across the 7 sands (one region, one lab), (b) world weights with
BS6-3 public at 0.9 (fable7 / codex9 reweighted by v11), (c) optional soft observation of BS6-3's public-fit reported
F(0.2)=25.3+-3 (fable7, nine scores). The shared width then transfers what BS6-3 says about breadth to the private sands."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.argv = ["x", "0.65"]; import p04_final as Q
P = Q.P
def sample(sig_mu, worlds, obs_bs6=False, pint=0.65, seed=0, N=500000, sh_sig=0.04, id_sig=0.03):
    rng = np.random.default_rng(seed); base = Q.base
    sh = rng.normal(0, 0.06, (N, 1)); idio = np.sqrt(base.logsd.values ** 2 - 0.06 ** 2)
    d50 = base.d50.values * 10 ** (sh + rng.normal(0, 1, (N, 7)) * idio); z = np.log10(d50 / base.d50.values)
    ss = rng.normal(0, sh_sig, (N, 1)); sig = np.clip(sig_mu + ss + rng.normal(0, id_sig, (N, 7)) + 0.2 * z, 0.08, 0.45)
    f63 = np.clip(P.v8.loc[P.IDS, '0.063'].values * np.exp(rng.normal(0, 0.45, (N, 7))), 0.3, 15)
    F2 = np.clip(P.v8.loc[P.IDS, '2'].values + rng.normal(0, 1, (N, 7)), 92, 100); hyd = rng.random((N, 7)) < 0.12
    interp = np.broadcast_to(rng.random((N, 1)) < pint, (N, 7))
    T = Q.build(d50, sig, f63, F2, hyd, interp)
    dl = P.emd(T, P.v9.loc[P.IDS].values) - P.emd(T, P.v8.loc[P.IDS].values); w = np.zeros(N)
    for ws, p in worlds:
        lk = norm.pdf(dl[:, list(ws)].sum(1), 0.51, 0.05)
        if obs_bs6 and 0 in ws: lk = lk * norm.pdf(T[:, 0, 4], 25.3, 3.0)
        w += p * lk / lk.mean()
    return dict(T=T, w=w / w.sum(), d50=d50, sig=sig, ss=ss[:, 0])
W90 = [((0,), .90), ((2, 5), .06), ((0, 2), .02), ((2, 6), .01), ((6,), .01)]
if __name__ == "__main__":
    mu = Q.true_sig_mu()
    V = {"shared sig, codex9 worlds": dict(sig_mu=mu, worlds=P.WORLDS), "shared sig, BS6-3 0.9": dict(sig_mu=mu, worlds=W90),
         "shared sig, BS6-3 0.9 + broad obs": dict(sig_mu=mu, worlds=W90, obs_bs6=True)}
    post = {k: sample(**v, seed=i + 31) for i, (k, v) in enumerate(V.items())}
    cands = {k: Q.medrows(p["T"], p["w"]) for k, p in post.items()}
    for f in ["rows_final_main.csv", "rows_final_pooled.csv"]: cands[f] = pd.read_csv(f).set_index("sample_id")[P.COLS].loc[P.IDS].values
    cands["v11"] = pd.read_csv(f"{Q.R}/submission_v11_private_median.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values
    cands["fable7"] = pd.read_csv(f"{Q.R}/research/fable7/rows.csv").drop_duplicates("sample_id", keep="last").set_index("sample_id")[P.COLS].loc[P.IDS].values
    res = []
    for vk, p in post.items():
        for ck, rows in cands.items():
            e = (p["w"][:, None] * P.emd(p["T"], rows)).sum(0)
            res.append(dict(variant=vk, cand=ck, mean_all=e.mean(), mean_private6=e[1:].mean(), **dict(zip(P.NAMES, e.round(2)))))
    res = pd.DataFrame(res); res.to_csv("shared_scores.csv", index=False); pd.set_option("display.width", 250)
    print(res.pivot(index="cand", columns="variant", values="mean_private6").round(2).to_string())
    for k, p in post.items():
        print(k, "shared width offset p10/50/90", [round(float(Q.wq(p["ss"], p["w"], q)), 3) for q in (.1, .5, .9)],
              "true sigma medians", [round(float(Q.wq(p["sig"][:, i], p["w"], .5)), 3) for i in range(7)])
        print(pd.DataFrame(cands[k], index=P.NAMES, columns=P.COLS).round(2).iloc[:, 3:7].to_string())
        pd.DataFrame(cands[k], columns=P.COLS).assign(sample_id=P.IDS)[["sample_id"] + P.COLS].round(2).to_csv(f"rows_shared_{list(V).index(k)}.csv", index=False)
