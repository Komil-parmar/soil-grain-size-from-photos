"""Estimator O (a13: area-weighted left-truncated lognormal of Cellpose minor axes, floor 0.2 mm, >=15 grains, x0.9)
re-validated on all SandSnap samples in the test regime. Per-sample pooled fit and per-photo-median fit.
Output O_samples.csv and printed tables of bias/scatter vs d50."""
import glob, numpy as np, pandas as pd, sys
from common5 import *
TAG = sys.argv[1] if len(sys.argv) > 1 else "hf"
T = pd.read_parquet(f"{O5}/tiles.parquet")

def load_particles(tag=TAG):
    fs = glob.glob(f"{O5}/seg_{tag}/*.parquet")
    P = pd.concat([pd.read_parquet(f) for f in fs]) if fs else pd.DataFrame()
    if tag == "hf":   # opus2 run, identical settings (hf-matched blur, mm_px, same crop path) for the 10 original sites
        old = pd.read_parquet(f"{R}/research/opus2/ss_particles_match.parquet"); old["path"] = old.path.str.replace("\\", "/")
        pm = T.set_index("path")
        old = old[old.path.isin(pm.index)]
        old["tid"] = pm.loc[old.path, "tid"].values; old["sample"] = pm.loc[old.path, "sample"].values
        old["crop"] = old.crop + 100
        P = pd.concat([P, old[["tid", "crop", "area", "minor", "major", "sample"]]])
    P = P.merge(T[["tid", "photo"]], on="tid")
    P["cid"] = P.tid + "_" + P.crop.astype(str)
    return P

if __name__ == "__main__":
    P = load_particles()
    lab = T.groupby("sample").agg(site=("site", "first"), d50=("d50", "first"), d16=("d16", "first"), d84=("d84", "first"), sig=("sigma_sieve", "first"), sig_hf=("sig_hf", "median"), z=("z", "median"))
    rows = []
    for si, g in P.groupby("sample"):
        mu, s, n = ofit(g.minor, g.area)
        ph = [ofit(gp.minor, gp.area) for _, gp in g.groupby("photo")]
        ph = [p for p in ph if np.isfinite(p[0])]
        rows.append(dict(sample=si, n_crops=g.cid.nunique(), n_grains=int(g.area.notna().sum()), n_floor=n, O=K * 10 ** mu if np.isfinite(mu) else np.nan, s=s,
                         O_ph=K * 10 ** np.median([p[0] for p in ph]) if ph else np.nan, n_ph=len(ph)))
    D = lab.join(pd.DataFrame(rows).set_index("sample"), how="inner")
    D["ratio"] = D.O / D.d50; D["lr"] = np.log(D.ratio); D["ratio_ph"] = D.O_ph / D.d50
    D["grains_per_crop"] = D.n_floor / D.n_crops
    D.to_csv(f"{O5}/O_samples_{TAG}.csv")
    pd.set_option("display.width", 250)
    print(D.sort_values("d50").round(3).to_string())
    bins = [0.1, 0.22, 0.25, 0.30, 0.35, 0.40, 0.50, 0.75]
    D["bin"] = pd.cut(D.d50, bins)
    G = D.groupby("bin", observed=True).agg(n=("d50", "size"), n_ok=("O", lambda v: v.notna().sum()), gpc=("grains_per_crop", "median"),
        bias=("lr", lambda v: np.exp(v.mean())), sd=("lr", lambda v: np.exp(v.std())), med_ratio=("ratio", "median"))
    print(G.round(3).to_string())
    ok = D.O.notna()
    for lo, hi in [(0.25, 0.35), (0.22, 0.45), (0.25, 0.55)]:
        m = ok & (D.d50 >= lo) & (D.d50 < hi)
        print(f"d50 [{lo},{hi}): n={m.sum()} bias x{np.exp(D.lr[m].mean()):.3f} sd x{np.exp(D.lr[m].std()):.3f} rms x{np.exp(np.sqrt((D.lr[m]**2).mean())):.3f}")
    # sigma calibration
    m = ok & (D.sig > 0.03)
    print("sigma: sieve-minus-s mean %.3f  sd %.3f  corr(s,sig)=%.2f" % ((D.sig - D.s)[m].mean(), (D.sig - D.s)[m].std(), np.corrcoef(D.s[m], D.sig[m])[0, 1]))
