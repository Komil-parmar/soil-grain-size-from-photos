"""Calibrate scale-space granulometry on SandSnap (grouped LOO by sample), separately in the hf (blurrier) and f45 (test-like
sharpness) regimes; apply to test photos with 0..1 px added blur. Reports LOO rms (log10), slope, and test predictions."""
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
R = __import__("os").environ.get("SOIL_ROOT", ".")
T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet")[["tid", "sample", "d50", "site"]]
F = pd.read_parquet(f"{R}/research/opus7/ss_scalespace.parquet").merge(T, on="tid")
X = pd.read_parquet(f"{R}/research/opus7/test_scalespace.parquet")
EB = [f"eb{k}" for k in range(18)]; ED = [f"ed{k}" for k in range(18)]
SIG = 0.7 * 1.15 ** np.arange(18)
def design(D):
    eb = D[EB].values; ed = D[ED].values
    nb = eb / eb.sum(1, keepdims=True); nd = ed / ed.sum(1, keepdims=True)
    cen_b = (nb * np.log10(SIG)).sum(1); cen_d = (nd * np.log10(SIG)).sum(1)
    Z = np.column_stack([np.log(nb + 1e-6), np.log(nd + 1e-6), cen_b, cen_d, np.log10(D.nblob.values + 1e-9), np.log10(D.rb_a.values)])
    return Z, cen_b, cen_d
res = {}
for tag in ["hf", "f45"]:
    D = F[F.tag == tag].groupby("sample").mean(numeric_only=True); D["site"] = F[F.tag == tag].groupby("sample").site.first()
    Z, cb, cd = design(D); y = np.log10(D.d50.values)
    # 1-feature physical estimators (linear calibration in log-log)
    for nm, x in [("centroid_bright", cb), ("blob_area_r", np.log10(D.rb_a.values)), ("blob_density", np.log10(D.nblob.values))]:
        p = np.zeros_like(y)
        for i in range(len(y)):
            m = np.arange(len(y)) != i; b = np.polyfit(x[m], y[m], 1); p[i] = np.polyval(b, x[i])
        b = np.polyfit(x, y, 1)
        res[(tag, nm)] = (b, None)
        print(f"{tag:4s} {nm:16s} LOO rms {np.sqrt(np.mean((p-y)**2)):.3f} corr {np.corrcoef(x,y)[0,1]:+.2f}")
    p = np.zeros_like(y)
    for i in range(len(y)):
        m = np.arange(len(y)) != i; mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))).fit(Z[m], y[m]); p[i] = mdl.predict(Z[i:i+1])[0]
    mm = (D.d50 > 0.25) & (D.d50 < 0.6)
    print(f"{tag:4s} ridge(all)       LOO rms {np.sqrt(np.mean((p-y)**2)):.3f}  in 0.25-0.6: {np.sqrt(np.mean((p-y)[mm]**2)):.3f}  slope {np.polyfit(y,p,1)[0]:.2f}")
    mdl = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 3, 20))).fit(Z, y); res[(tag, "ridge")] = mdl
    pd.DataFrame(dict(sample=D.index, d50=D.d50, pred=10 ** p, site=D.site)).to_csv(f"{R}/research/opus7/ss_loo_{tag}.csv", index=False)
    # apply to test
    G = X.groupby(["sample_id", "img", "add"]).mean(numeric_only=True).reset_index()
    Zt, cbt, cdt = design(G); G[f"ridge_{tag}"] = 10 ** mdl.predict(Zt)
    b = np.polyfit(cb, y, 1); G[f"cen_{tag}"] = 10 ** np.polyval(b, cbt)
    b = np.polyfit(np.log10(D.rb_a.values), y, 1); G[f"blob_{tag}"] = 10 ** np.polyval(b, np.log10(G.rb_a.values))
    X2 = G
    out = G.groupby(["sample_id", "add"])[[f"ridge_{tag}", f"cen_{tag}", f"blob_{tag}"]].apply(lambda d: np.exp(np.log(d).mean())).unstack("add")
    print(out.round(3).to_string())
    G.to_csv(f"{R}/research/opus7/test_ss_pred_{tag}.csv", index=False)
