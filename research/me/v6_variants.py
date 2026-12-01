"""Sand-row variants of v5: replace d50 (keep v5 sigma, fines and gravel tails) and report EMD distance to v5."""
import sys, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, "src")
from common import emd_rows
S = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200])
def curve(d50, sig, x):
    core = norm.cdf((np.log10(S) - np.log10(d50)) / sig); F = x.copy(); f, F2 = x[3], x[6]
    F[4:6] = f + (F2 - f) * (core[4:6] - core[3]) / (core[6] - core[3]); return np.round(np.maximum.accumulate(F), 2)
def implied(x):
    g2 = (x[4]-x[3])/(x[6]-x[3]); g6 = (x[5]-x[3])/(x[6]-x[3]); z2, z6 = norm.ppf(g2), norm.ppf(g6)
    sig = 0.5/(z6-z2); return 10**(np.log10(0.2)-z2*sig), sig
if __name__ == "__main__":
    v5 = pd.read_csv("submission_v5.csv"); o5 = pd.read_csv("research/opus5/test_sands.csv")
    o5["sample_id"] = "HPC_" + o5.soil
    out = {}
    for name, w in [("opus5", 1.0), ("half", 0.5)]:
        v = v5.copy()
        for i, r in v.iterrows():
            m = o5[o5.sample_id == r.sample_id]
            if not len(m) or "9-4" in r.sample_id: continue
            x = r.values[1:].astype(float); d, s = implied(x)
            dn = 10**((1-w)*np.log10(d) + w*np.log10(m.d50.iloc[0]))
            v.iloc[i, 1:] = curve(dn, s, x); print(name, r.sample_id[:26].ljust(26), "d50 %.3f -> %.3f" % (d, dn), v.iloc[i, 5:7].values)
        out[name] = v; v.to_csv(f"research/me/v6_{name}.csv", index=False)
        e = emd_rows(v5.iloc[:, 1:].values, v.iloc[:, 1:].values); print(name, "per-row EMD vs v5", np.round(e, 2), "mean", np.mean(e).round(3))
