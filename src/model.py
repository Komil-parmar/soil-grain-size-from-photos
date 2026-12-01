"""Leave-one-soil-out CV + test prediction.
A: PLS on soil-averaged texture+segmentation features (all sieves).
B: per-sieve 1-feature linear 'physics' maps  passing(d) = a + b * area_cover(particles > d)  for coarse sieves,
   which extrapolate to gravel/cobble soils absent from train; 63 mm reuses the 20 mm slope.
"""
import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from common import *

T = pd.read_parquet(f"{ROOT}/cache/feat_tex.parquet")
S = pd.read_parquet(f"{ROOT}/cache/feat_seg.parquet")
F = T.merge(S.drop(columns=["path", "split", "phone", "ppm", "sample_id"]), on="img")
tex = [c for c in F.columns if c.startswith(("dog_", "gm_", "lv_"))]
seg = [c for c in F.columns if c.startswith(("fine_", "coarse_"))]
G = F.groupby(["split", "sample_id"])[tex + seg].mean()
Y = labels(); ids = Y.index.values; y = Y.values
Xtr = G.loc["train"].loc[ids]; Xte = G.loc["test"]
COV = {"2": "fine_cov_gt2", "6.3": "fine_cov_gt6.3", "20": "coarse_cov_gt20"}

def fit_pred_A(Xa, ya, Xb, cols, k):
    m = make_pipeline(StandardScaler(), PLSRegression(k)).fit(Xa[cols].values, ya)
    return m.predict(Xb[cols].values)

def fit_pred_B(Xa, ya, Xb):
    out = {}
    for s, c in COV.items():
        j = COLS.index(s)
        m = LinearRegression().fit(Xa[[c]].values, ya[:, j]); out[s] = m.predict(Xb[[c]].values)
        if s == "20":
            out["63"] = 100.0 + m.coef_[0] * Xb["coarse_cov_gt63"].values   # 22/24 train soils pass 100% at 63 mm
    return out

def predict(Xa, ya, Xb, cols, k, useB):
    P = fit_pred_A(Xa, ya, Xb, cols, k)
    if useB:
        B = fit_pred_B(Xa, ya, Xb)
        for s, v in B.items():
            j = COLS.index(s)
            P[:, j] = v if s == "63" else (P[:, j] + v) / 2 if useB == "avg" else v
        P[:, COLS.index("63")] = np.minimum(P[:, COLS.index("63")], 100)
    return fix(P)

def loso(cols, k, useB):
    P = np.zeros_like(y)
    for i in range(len(ids)):
        m = np.arange(len(ids)) != i
        P[i] = predict(Xtr[m], y[m], Xtr.iloc[[i]], cols, k, useB)[0]
    return P

if __name__ == "__main__":
    for s, c in COV.items():
        print(f"corr passing({s}) vs {c}: {np.corrcoef(Xtr[c], Y[s])[0,1]:.3f}")
    res = []
    for cn, cols in {"tex": tex, "seg": seg, "tex+seg": tex + seg}.items():
        for k in [1, 2, 3, 4]:
            for useB in [False, "avg", "only"]:
                P = loso(cols, k, useB); res.append((cn, k, useB, emd(y, P)))
    R = pd.DataFrame(res, columns=["feats", "k", "B", "cv"]).sort_values("cv"); print(R.head(15).to_string())
