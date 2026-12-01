"""sand_rows.csv = per-sieve mean of rows_final_pooled.csv (p04: 9 prior variants pooled) and rows_shared_2.csv (p05: shared
sorting, BS6-3 public at 0.9, plus fable7's broad BS6-3 public fit as a soft observation). Then re-score against v8 / v11 /
fable7 / me-v11_interp under p04-main and p05-broad posteriors (fresh draws)."""
import sys, numpy as np, pandas as pd
sys.argv = ["x", "0.65"]; import p04_final as Q, p05_shared as Z
P = Q.P
a = pd.read_csv("rows_final_pooled.csv").set_index("sample_id")[P.COLS]; b = pd.read_csv("rows_shared_2.csv").set_index("sample_id")[P.COLS]
m = ((a + b.loc[a.index]) / 2).values; m = np.maximum.accumulate(m, 1); m[:, -1] = 100; m[:, :3] = 0
out = pd.DataFrame(m.round(2), columns=P.COLS); out.insert(0, "sample_id", a.index); out.to_csv("sand_rows.csv", index=False); print(out.to_string())
cands = {"opus7 sand_rows": out.set_index("sample_id").loc[P.IDS].values,
         "v8": P.v8.loc[P.IDS].values, "v11": pd.read_csv(f"{Q.R}/submission_v11_private_median.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values,
         "v11_interp(me)": pd.read_csv(f"{Q.R}/research/me/v11_interp.csv").set_index("sample_id")[P.COLS].loc[P.IDS].values,
         "fable7": pd.read_csv(f"{Q.R}/research/fable7/rows.csv").drop_duplicates("sample_id", keep="last").set_index("sample_id")[P.COLS].loc[P.IDS].values}
posts = {"p04 main (seed 99)": Q.sample(sig_mu=Q.true_sig_mu(), seed=99, N=300000),
         "p04 p_interp=1": Q.sample(sig_mu=Q.true_sig_mu(), pint=1.0, seed=98, N=300000),
         "p04 opus5 width rule": Q.sample(sig_mu=np.sqrt(np.maximum(0.2, Q.S_O + 0.03) ** 2 + Q.HET ** 2), sig_sd=0.064, seed=97, N=300000),
         "p05 broad obs": Z.sample(sig_mu=Q.true_sig_mu(), worlds=Z.W90, obs_bs6=True, seed=96, N=300000)}
rows = []
for pk, p in posts.items():
    for ck, r in cands.items():
        e = (p["w"][:, None] * P.emd(p["T"], r)).sum(0); rows.append(dict(posterior=pk, cand=ck, private6=e[1:].mean().round(2), **dict(zip(P.NAMES, e.round(2)))))
R_ = pd.DataFrame(rows); R_.to_csv("final_check.csv", index=False); pd.set_option("display.width", 250)
print(R_.pivot(index="cand", columns="posterior", values="private6").to_string())
print(R_[R_.posterior == "p04 main (seed 99)"].set_index("cand")[P.NAMES].to_string())
