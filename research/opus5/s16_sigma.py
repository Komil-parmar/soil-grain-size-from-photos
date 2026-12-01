"""Learned sigma (sieve sorting) estimators vs O's spread s, grouped LOO on valid SandSnap samples; applied to test."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut, KFold
S = pd.read_pickle("learn_state_valid.pkl"); D, Dt, sets = S["D"], S["Dt"], S["sets"]
D = D[(D.sig > 0.03) & (D.sig < 0.45)].copy()
for X in (D, Dt):
    X["spr"] = X["aq0.9"].astype(float) - X["aq0.25"].astype(float); X["spr2"] = X["aq0.75"].astype(float) - X["aq0.25"].astype(float)
med = D.median(numeric_only=True).fillna(0)
F = {"s only (linear)": ["s"], "spread quantiles": ["s", "spr", "spr2"], "cellpose all": sets["cellpose"] + ["spr", "spr2"], "texture": sets["texture"]}
y = D.sig.values; rows = []
for nm, c in F.items():
    for mn, mk in [("ridge", lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))), ("rf", lambda: RandomForestRegressor(300, min_samples_leaf=3, random_state=0, n_jobs=4))]:
        X = D[c].astype(float).fillna(med[c]).values; Xt = Dt[c].astype(float).fillna(med[c]).values; p = np.zeros(len(D))
        cv = LeaveOneOut() if mn == "ridge" else KFold(10, shuffle=True, random_state=0)
        for tr, va in cv.split(X): p[va] = mk().fit(X[tr], y[tr]).predict(X[va])
        pt = mk().fit(X, y).predict(Xt)
        o = dict(est=f"{nm}/{mn}", rms=np.sqrt(np.mean((p - y) ** 2)), corr=np.corrcoef(p, y)[0, 1])
        for s in sorted(Dt.sample_id.unique()): o[s[4:]] = round(np.median(pt[Dt.sample_id.values == s]), 3)
        rows.append(o)
o = dict(est="constant", rms=y.std(), corr=0)
rows.append(o)
pd.set_option("display.width", 250); print(f"n={len(D)} sieve sigma mean {y.mean():.3f} sd {y.std():.3f}"); print(pd.DataFrame(rows).round(3).to_string())
print("test s per sand:", Dt.groupby("sample_id").s.median().round(3).to_dict())
