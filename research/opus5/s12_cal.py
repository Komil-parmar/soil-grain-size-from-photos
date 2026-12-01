"""Calibration curves of O on SandSnap (valid regime gpc>=3): identity, constant, forward linear E[log d50|log O]
(LOO), inverse linear; plus covariates s and log gpc. Applied to the test sands' O."""
import numpy as np, pandas as pd
from common5 import *
D = pd.read_csv(f"{O5}/O_samples_hf.csv", index_col=0)
D = D[D.O.notna() & (D.grains_per_crop >= 3)].copy()
D["y"] = np.log10(D.d50); D["x"] = np.log10(D.O); D["lg"] = np.log10(D.grains_per_crop)
Tt = pd.read_pickle(f"{O5}/final_state.pkl")["Tt"]
Pt = pd.read_parquet(f"{R}/research/me/particles_dense.parquet")
gpc_t = {sid[4:]: np.median([(gi.minor > 0.2).sum() / gi.crop.nunique() for _, gi in g.groupby("img")]) for sid, g in Pt.groupby("sample_id")}
Tt["x"] = np.log10(Tt.O); Tt["lg"] = np.log10(Tt.soil.map(gpc_t))
def loo(cols, D=D):
    e = []
    for i in range(len(D)):
        m = np.arange(len(D)) != i
        X = np.c_[np.ones(m.sum()), D[cols].values[m]]; b = np.linalg.lstsq(X, D.y.values[m], rcond=None)[0]
        e.append(np.r_[1, D[cols].values[i]] @ b - D.y.values[i])
    return np.array(e)
pd.set_option("display.width", 250)
print(f"valid samples n={len(D)}, d50 {D.d50.min():.3f}-{D.d50.max():.3f}; sd(log d50) {D.y.std():.3f}")
print(f"forward slope (log d50 on log O) {np.polyfit(D.x, D.y, 1)[0]:.2f}; response slope (log O on log d50) {np.polyfit(D.y, D.x, 1)[0]:.2f}; corr {np.corrcoef(D.x, D.y)[0,1]:.2f}")
res = {"identity O": D.x - D.y, "constant (LOO mean)": np.array([D.y.drop(D.index[i]).mean() - D.y.iloc[i] for i in range(len(D))]),
       "forward lin(log O)": loo(["x"]), "forward lin(log O, s)": loo(["x", "s"]), "forward lin(log O, s, log gpc)": loo(["x", "s", "lg"])}
for k, e in res.items():
    m = (D.d50 >= 0.25) & (D.d50 < 0.35)
    print(f"  {k:32s} LOO rms {np.sqrt(np.mean(e**2)):.4f} (x{10**np.sqrt(np.mean(e**2)):.3f}) | d50 .25-.35: rms {np.sqrt(np.mean(e[m.values]**2)):.4f} bias {np.mean(e[m.values]):+.4f}")
for cols in [["x"], ["x", "s"], ["x", "s", "lg"]]:
    X = np.c_[np.ones(len(D)), D[cols].values]; b = np.linalg.lstsq(X, D.y.values, rcond=None)[0]
    Tt["fw_" + "_".join(cols)] = 10 ** (np.c_[np.ones(len(Tt)), Tt[cols].values] @ b)
bi = np.polyfit(D.y, D.x, 1); Tt["inverse"] = 10 ** ((Tt.x - bi[1]) / bi[0])
print(Tt.drop(columns=["photos"]).round(3).to_string())
Tt.to_csv(f"{O5}/test_calibrations.csv", index=False)
