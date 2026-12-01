"""Paired blur sensitivity of O: hf-matched blur vs fixed 0.45 px (r99 match, fable5) on the same samples/crops."""
import numpy as np, pandas as pd
from common5 import *
from s04_O import load_particles
T = pd.read_parquet(f"{O5}/tiles.parquet"); lab = T.groupby("sample").agg(d50=("d50", "first"), sig=("sigma_sieve", "first"), sig_hf=("sig_hf", "median"))
out = {}
for tag in ["hf", "f45"]:
    P = load_particles(tag); r = {}
    for si, g in P.groupby("sample"):
        mu, s, n = ofit(g.minor, g.area); r[si] = dict(O=K * 10 ** mu if np.isfinite(mu) else np.nan, s=s, gpc=n / g.cid.nunique())
    out[tag] = pd.DataFrame(r).T.add_suffix("_" + tag)
D = lab.join(out["hf"], how="inner").join(out["f45"], how="inner").dropna()
D = D[D.gpc_hf >= 3]
for t in ["hf", "f45"]: D[f"r_{t}"] = D[f"O_{t}"] / D.d50
pd.set_option("display.width", 200); print(D.round(3).to_string())
for t in ["hf", "f45"]:
    lr = np.log(D[f"r_{t}"]); print(f"{t}: n={len(D)} geo-mean O/label {np.exp(lr.mean()):.3f} (se {lr.std()/np.sqrt(len(D)):.3f}) sd x{np.exp(lr.std()):.3f};  sigma: sieve - s = {np.mean(D.sig - D['s_'+t]):+.3f} (sd {np.std(D.sig - D['s_'+t]):.3f})")
print("paired ratio O_f45/O_hf: %.3f  (median sig_hf %.2f -> 0.45 px)" % (np.exp(np.log(D.O_f45 / D.O_hf).mean()), D.sig_hf.median()))
D.to_csv(f"{O5}/blur_paired.csv")
