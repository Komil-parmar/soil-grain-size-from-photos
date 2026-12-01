"""Apply selected estimators to every test sand (fixes the per-sand key collision in s07's summary table).
Uses learn_state_valid.pkl (features of the valid SandSnap samples + per-photo test features)."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from common5 import *
S = pd.read_pickle(f"{O5}/learn_state_valid.pkl"); D, Dt, sets = S["D"], S["Dt"], S["sets"]
med = D.median(numeric_only=True).fillna(0)
M = {"rf": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=4),
     "gbm": lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=5, l2_regularization=1.0, random_state=0),
     "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
     "pls2": lambda: make_pipeline(StandardScaler(), PLSRegression(2))}
SEL = [("cellpose", "rf"), ("cp_small", "rf"), ("cp_small", "gbm"), ("cp_small", "pls2"), ("tex_small", "pls2"), ("texture", "ridge"), ("both", "ridge"), ("both", "rf")]
rows, loo = [], {}
tl = (D.fz_dist <= D.fz_dist.quantile(0.33)).values
for sn, mn in SEL:
    c = sets[sn]; X = D[c].fillna(med[c]).fillna(0).values; Xt = Dt[c].fillna(med[c]).fillna(0).values; y = D.y.values
    p = np.zeros(len(D)); cv = LeaveOneGroupOut() if mn in ("ridge", "pls2") else GroupKFold(10)
    for tr, va in cv.split(X, y, D.index.values): p[va] = np.ravel(M[mn]().fit(X[tr], y[tr]).predict(X[va]))
    e = p - y; loo[f"{sn}/{mn}"] = p
    pt = np.ravel(M[mn]().fit(X, y).predict(Xt))
    o = dict(est=f"{sn}/{mn}", rms=np.sqrt(np.mean(e ** 2)), rms_testlike=np.sqrt(np.mean(e[tl] ** 2)))
    for s in sorted(Dt.sample_id.unique()): o[s[4:]] = round(10 ** np.median(pt[Dt.sample_id.values == s]), 3)
    rows.append(o)
eO = np.log10(D.O) - D.y
o = dict(est="O (identity)", rms=np.sqrt(np.mean(eO ** 2)), rms_testlike=np.sqrt(np.mean(eO[tl] ** 2)))
for s in sorted(Dt.sample_id.unique()): o[s[4:]] = round(K * 10 ** np.median(Dt.mu.values[Dt.sample_id.values == s].astype(float)), 3)
rows.append(o)
o = dict(est="constant (SandSnap mean)", rms=D.y.std(), rms_testlike=np.sqrt(np.mean((D.y[tl] - D.y.mean()) ** 2)))
for s in sorted(Dt.sample_id.unique()): o[s[4:]] = round(10 ** D.y.mean(), 3)
rows.append(o)
pd.set_option("display.width", 300); Rr = pd.DataFrame(rows); print(Rr.round(3).to_string()); Rr.to_csv(f"{O5}/test_estimates_all.csv", index=False)
pd.DataFrame(loo, index=D.index).assign(y=D.y, O=np.log10(D.O), d50=D.d50, testlike=tl).to_csv(f"{O5}/loo_predictions.csv")
