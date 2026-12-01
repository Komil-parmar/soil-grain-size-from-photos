"""DIN-sieve interpolation hypothesis (fable7 4a): the lab sieves at 0.063,0.125,0.25,0.5,1,2 mm and reports F(0.2), F(0.63)
by linear interpolation in log(d). Apply it to the v11 sand rows (exact lognormal band values) and report the change."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "research/me"); sys.path.insert(0, "src")
from v6_variants import implied
from common import emd_rows
v = pd.read_csv("submission_v11_private_median.csv"); out = v.copy()
def band(d, s, f, F2, x):
    z = lambda q: norm.cdf((np.log10(q) - np.log10(d)) / s)
    return f + (F2 - f) * (z(x) - z(0.063)) / (z(2) - z(0.063))
def li(x, a, b, Fa, Fb): return Fa + (Fb - Fa) * np.log(x / a) / np.log(b / a)
for i, r in v.iterrows():
    x = r.values[1:].astype(float)
    if x[6] < 95: continue
    d, s = implied(x); f, F2 = x[3], x[6]
    F125, F25, F5, F1 = [band(d, s, f, F2, q) for q in (0.125, 0.25, 0.5, 1.0)]
    n2, n63 = li(0.2, 0.125, 0.25, F125, F25), li(0.63, 0.5, 1.0, F5, F1)
    out.iloc[i, 5], out.iloc[i, 6] = round(n2, 2), round(n63, 2)
    print(r.sample_id[:24].ljust(24), "d50 %.3f sig %.3f  F.2 %.1f->%.1f  F.63 %.1f->%.1f" % (d, s, x[4], n2, x[5], n63))
e = emd_rows(v.iloc[:, 1:].values, out.iloc[:, 1:].values); print("EMD per row", np.round(e, 2))
out.to_csv("research/me/v11_interp.csv", index=False)
