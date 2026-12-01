"""Estimator O (calibrated on SandSnap: ratio 1.00) applied to the dense crops: per-photo and per-crop-block
area-weighted left-truncated lognormal fit; bootstrap over crops for the per-soil uncertainty."""
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import minimize
R = __import__("os").environ.get("SOIL_ROOT", ".")
L = np.log10(0.20); K = 0.9
def tfit(x, w):
    def nll(p):
        mu, ls = p; s = np.exp(ls)
        return -(w * (norm.logpdf(x, mu, s) - norm.logsf(L, mu, s))).sum() / w.sum()
    r = minimize(nll, [np.average(x, weights=w), np.log(0.18)], method="Nelder-Mead")
    return r.x[0], np.exp(r.x[1])
D = pd.read_parquet(f"{R}/research/me/particles_dense.parquet")
old = pd.read_parquet(f"{R}/cache/particles_hires.parquet")
rng = np.random.default_rng(0); rows = []
for s, g in D.groupby("sample_id"):
    ph = []
    for img, gi in g.groupby("img"):
        x = np.log10(gi.minor.values); m = x > L
        mu, sg = tfit(x[m], gi.area.values[m]); ph.append((mu, sg, m.sum()))
    mu_med = np.median([p[0] for p in ph]); sg_med = np.median([p[1] for p in ph])
    # bootstrap: resample crops within each photo
    bs = []
    for _ in range(200):
        mus = []
        for img, gi in g.groupby("img"):
            cr = rng.choice(gi.crop.unique(), gi.crop.nunique(), replace=True)
            gg = pd.concat([gi[gi.crop == c] for c in cr]); x = np.log10(gg.minor.values); m = x > L
            mus.append(tfit(x[m], gg.area.values[m])[0])
        bs.append(np.median(mus))
    go = old[old.sample_id == s]; x = np.log10(go.minor.values)
    rows.append(dict(soil=s[4:], n_grains=len(g), photos=len(ph),
                     d50_dense=round(10 ** mu_med * K, 3), d50_photos=[round(10 ** p[0] * K, 3) for p in ph],
                     ci80=(round(10 ** np.quantile(bs, .1) * K, 3), round(10 ** np.quantile(bs, .9) * K, 3)),
                     sigma_fit=round(sg_med, 3), sigma_cal=round(sg_med + 0.048, 3)))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
T = pd.DataFrame(rows); print(T.to_string(index=False)); T.to_csv(f"{R}/research/me/dense_fit.csv", index=False)
