"""Variants of O: truncation floor (0.20-0.32 mm) and weighting, to fight the detection-limit bias that makes O
flat for true d50 0.24-0.32 mm. Factor K recalibrated leave-one-sample-out. Same variants applied to the test sands."""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from common5 import *
from s04_O import load_particles
TAG = sys.argv[1] if len(sys.argv) > 1 else "hf"
T = pd.read_parquet(f"{O5}/tiles.parquet")
lab = T.groupby("sample").agg(site=("site", "first"), d50=("d50", "first"), sig=("sigma_sieve", "first"))
P = load_particles(TAG)
Pt = pd.read_parquet(f"{R}/research/me/particles_dense.parquet")
FLO = [0.20, 0.23, 0.26, 0.29, 0.32]
rows, trows = [], []
for fl in FLO:
    Lf = np.log10(fl)
    for wt in ["area", "num"]:
        for si, g in P.groupby("sample"):
            w = g.area if wt == "area" else np.ones(len(g))
            mu, s, n = ofit(g.minor, w, nmin=15, Lf=Lf); rows.append(dict(fl=fl, wt=wt, sample=si, mu=mu, s=s, n=n, gpc=n / g.cid.nunique()))
        for sid, g in Pt.groupby("sample_id"):
            ph = []
            for _, gi in g.groupby("img"):
                w = gi.area if wt == "area" else np.ones(len(gi)); ph.append(ofit(gi.minor, w, nmin=15, Lf=Lf))
            trows.append(dict(fl=fl, wt=wt, soil=sid[4:], mu=np.nanmedian([p[0] for p in ph]), s=np.nanmedian([p[1] for p in ph]), n=np.median([p[2] for p in ph])))
V = pd.DataFrame(rows).join(lab, on="sample"); Tt = pd.DataFrame(trows)
V["ld"] = np.log10(V.d50)
pd.set_option("display.width", 250)
out = []
for (fl, wt), g in V.groupby(["fl", "wt"]):
    g = g[g.mu.notna() & (g.d50 >= 0.235)]
    # LOO factor: log d50 = mu + k
    e = []
    for i in range(len(g)):
        m = np.arange(len(g)) != i; k = np.median((g.ld - g.mu).values[m]); e.append(g.mu.values[i] + k - g.ld.values[i])
    g = g.assign(e=e); kall = np.median(g.ld - g.mu)
    o = dict(fl=fl, wt=wt, n=len(g), K=10 ** kall, rms=np.sqrt(np.mean(np.square(e))))
    for lo, hi in [(0.235, 0.28), (0.28, 0.32), (0.32, 0.36), (0.36, 0.42), (0.42, 0.75)]:
        q = g[(g.d50 >= lo) & (g.d50 < hi)]; o[f"b{lo}"] = round(10 ** q.e.mean(), 3) if len(q) else np.nan; o[f"n{lo}"] = len(q)
    # slope of log O on log d50 (1 = unbiased response)
    o["slope"] = np.polyfit(g.ld, g.mu, 1)[0]
    tt = Tt[(Tt.fl == fl) & (Tt.wt == wt)]
    for r in tt.itertuples(): o[r.soil[:12]] = round(10 ** (r.mu + kall), 3)
    out.append(o)
O = pd.DataFrame(out); print(O.round(3).to_string()); O.to_csv(f"{O5}/floor_variants_{TAG}.csv", index=False)
V.to_parquet(f"{O5}/floor_V_{TAG}.parquet"); Tt.to_csv(f"{O5}/floor_test.csv", index=False)
