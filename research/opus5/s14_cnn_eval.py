import sys, numpy as np, pandas as pd
from common5 import *
tag = sys.argv[1]
T = pd.read_parquet(f"{O5}/tiles.parquet"); lab = T.groupby("sample").agg(d50=("d50", "first"), sig=("sigma_sieve", "first"))
o = pd.read_csv(f"{O5}/cnn_oof_{tag}.csv"); s = o.groupby("sample").agg(lp=("ld50px", "mean"), sg=("sig", "mean")).join(lab)
s["e"] = s.lp - np.log10(19.525) - np.log10(s.d50)
V = pd.read_csv(f"{O5}/O_samples_hf.csv", index_col=0); valid = V.index[V.O.notna() & (V.grains_per_crop >= 3)]
fz = pd.read_pickle(f"{O5}/learn_state_valid.pkl")["D"]; tl = fz.index[(fz.fz_dist <= fz.fz_dist.quantile(0.33)).values]
for nm, idx in [("all 86", s.index), ("O-valid", s.index.intersection(valid)), ("test-like third", s.index.intersection(tl)), ("d50 .25-.35", s.index[(s.d50 >= .25) & (s.d50 < .35)])]:
    e = s.e[idx]; print(f"{nm:16s} n={len(e)} rms {np.sqrt(np.mean(e**2)):.4f} bias {e.mean():+.4f} corr {np.corrcoef(s.lp[idx], np.log10(s.d50[idx]))[0,1]:.2f}")
m = s.sig > 0.03; print("sigma rms %.4f (const %.4f)" % (np.sqrt(np.mean((s.sg - s.sig)[m] ** 2)), s.sig[m].std()))
t = pd.read_csv(f"{O5}/cnn_test_{tag}.csv"); t["d50"] = 10 ** t.ld50px / 19.525
print(t.groupby("sample_id").agg(d50=("d50", "median"), d50_min=("d50", "min"), d50_max=("d50", "max"), sig=("sig", "median")).round(3).to_string())
