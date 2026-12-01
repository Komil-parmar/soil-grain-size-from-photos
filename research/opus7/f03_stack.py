"""Do independent cues add to the CNN? Grouped-LOO stacking on SandSnap samples (one row per sample).
Cues: CNN (opus5 tag c, out-of-fold, f45 and hf), scale-space centroid / blob radius (f45, raw features), O (opus5, hf)."""
import numpy as np, pandas as pd, itertools
from sklearn.linear_model import LinearRegression
R = __import__("os").environ.get("SOIL_ROOT", ".")
c = pd.read_csv(f"{R}/research/opus7/cnn_c_oof_hf_f45_samples.csv").set_index("sample")
T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet")[["tid", "sample"]]
F = pd.read_parquet(f"{R}/research/opus7/ss_scalespace.parquet").merge(T, on="tid")
SIG = 0.7 * 1.15 ** np.arange(18); EB = [f"eb{k}" for k in range(18)]; ED = [f"ed{k}" for k in range(18)]
def cen(D, cols): e = D[cols].values; n = e / e.sum(1, keepdims=True); return (n * np.log10(SIG)).sum(1)
for tag in ["f45", "hf"]:
    D = F[F.tag == tag].groupby("sample").mean(numeric_only=True)
    c[f"cenb_{tag}"] = pd.Series(cen(D, EB), D.index); c[f"cend_{tag}"] = pd.Series(cen(D, ED), D.index); c[f"blob_{tag}"] = np.log10(D.rb_a)
O = pd.read_csv(f"{R}/research/opus5/O_samples_hf.csv").set_index("sample"); c["O"] = np.log10(O.O)
c["cnn_f45"] = np.log10(c.f45); c["cnn_hf"] = np.log10(c.hf); c["y"] = np.log10(c.d50)
def loo(cols, D):
    X = D[cols].values; y = D.y.values; p = np.zeros(len(y))
    for i in range(len(y)):
        m = np.arange(len(y)) != i; p[i] = LinearRegression().fit(X[m], y[m]).predict(X[i:i+1])[0]
    return p
for name, D in [("all", c.dropna(subset=["cnn_f45", "cenb_f45"])), ("O-valid", c.dropna()), ("O-valid 0.25-0.6", c.dropna()[(c.d50 > .25) & (c.d50 < .6)])]:
    print(f"--- {name} n={len(D)}")
    base = None
    for cols in [["cnn_f45"], ["cnn_hf"], ["cenb_f45"], ["blob_f45"], ["cenb_f45", "cend_f45", "blob_f45"], ["cnn_f45", "cenb_f45"], ["cnn_f45", "cenb_f45", "cend_f45", "blob_f45"], ["O"], ["cnn_f45", "O"], ["cnn_f45", "O", "cenb_f45", "blob_f45"]]:
        if "O" in cols and D.O.isna().any(): continue
        p = loo(cols, D); r = p - D.y.values
        print(f"  {'+'.join(cols):40s} LOO rms {np.sqrt(np.mean(r**2)):.4f}")
    # residual correlations of single-cue calibrations
    R_ = pd.DataFrame({k: loo([k], D) - D.y.values for k in ["cnn_f45", "cenb_f45", "blob_f45"] + (["O"] if not D.O.isna().any() else [])})
    print("  residual corr:\n", R_.corr().round(2).to_string())
c.to_csv(f"{R}/research/opus7/stack_table.csv")
