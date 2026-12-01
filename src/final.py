"""Structured model: coarse sieves from physical particle-coverage maps (+PLS when in-distribution),
fine sieves = predicted passing(2mm) x predicted normalised fine-curve shape. Writes submission.csv."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import KNeighborsRegressor
from model import *

FINE = COLS[:6]                       # 0.002 .. 0.63 mm
J2 = COLS.index("2")

def iso(p):
    p = np.clip(p, 0, 100).copy()
    for i in range(len(p)):
        p[i] = IsotonicRegression(y_min=0, y_max=100).fit_transform(np.arange(11), p[i])
    p[:, -1] = 100.0
    return p

def predict2(Xa, ya, Xb, cfg):
    A = fit_pred_A(Xa, ya, Xb, tex + seg, cfg["k"])
    B = fit_pred_B(Xa, ya, Xb)
    P = A.copy()
    for s in ["2", "6.3", "20"]:
        j = COLS.index(s); c = COV[s]
        ood = Xb[c].values > Xa[c].max() * 1.2
        P[:, j] = np.where(ood, B[s], cfg["wB"] * B[s] + (1 - cfg["wB"]) * A[:, j])
    P[:, COLS.index("63")] = np.minimum(B["63"], 100)
    # fine shape: ratio F(d)/F(2) predicted with kNN on texture (cannot extrapolate outside train shapes)
    r = ya[:, :6] / np.maximum(ya[:, [J2]], 1e-6)
    if cfg["shape"] == "knn":
        m = make_pipeline(StandardScaler(), KNeighborsRegressor(cfg["kn"])).fit(Xa[tex].values, r)
    else:
        m = make_pipeline(StandardScaler(), PLSRegression(cfg["k"])).fit(Xa[tex + seg].values, r)
    R = np.clip(m.predict(Xb[tex if cfg["shape"] == "knn" else tex + seg].values), 0, 1)
    P[:, :6] = R * np.clip(P[:, [J2]], 0, 100)
    return iso(P)

def loso2(cfg):
    P = np.zeros_like(y)
    for i in range(len(ids)):
        m = np.arange(len(ids)) != i
        P[i] = predict2(Xtr[m], y[m], Xtr.iloc[[i]], cfg)[0]
    return P

if __name__ == "__main__":
    res = []
    for k in [1, 2]:
        for wB in [0, 0.5, 1]:
            for shape, kn in [("pls", 0), ("knn", 3), ("knn", 5)]:
                cfg = dict(k=k, wB=wB, shape=shape, kn=kn); res.append({**cfg, "cv": emd(y, loso2(cfg))})
    R = pd.DataFrame(res).sort_values("cv"); print(R.to_string())

def write(cfg, name):
    sub = pd.read_csv(f"{ROOT}/sample_submission.csv")
    P = predict2(Xtr, y, Xte.loc[sub.sample_id], cfg)
    sub[sub.columns[1:]] = np.round(P, 4)
    assert (np.diff(sub.values[:, 1:].astype(float), axis=1) >= 0).all() and sub.values[:, 1:].astype(float).min() >= 0
    sub.to_csv(f"{ROOT}/{name}", index=False); return sub

# ---- Variant: sand-dominated test soils get their sand fractions from native-resolution grain measurement ----
FINES_PRIOR = 5.0                          # % < 0.063 mm assumed for clean sand (not observable from the photos)
SHAPE_BELOW = {"0.02": 0.50, "0.0063": 0.22, "0.002": 0.10}   # median train ratios F(d)/F(0.063)

def sand_override(sub, cov2_max=0.15, min_grains=100):
    HP = pd.read_parquet(f"{ROOT}/cache/particles_hires.parquet")
    sub = sub.copy()
    for i, sid in enumerate(sub.sample_id):
        g = HP[HP.sample_id == sid]
        if Xte.loc[sid, "fine_cov_gt2"] > cov2_max or len(g) < min_grains:
            continue
        v = g.area * g.minor                                   # volume proxy per grain
        F2 = sub.loc[i, "2"]; f = min(FINES_PRIOR, F2)
        for d in ["0.2", "0.63"]:
            q = v[g.minor < float(d)].sum() / v.sum()          # share of sand volume finer than d
            sub.loc[i, d] = f + (F2 - f) * q
        sub.loc[i, "0.063"] = f
        for d, r in SHAPE_BELOW.items(): sub.loc[i, d] = f * r
    vals = iso(sub[COLS].values.astype(float)); sub[COLS] = np.round(vals, 4)
    return sub
