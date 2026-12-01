import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from common import *
F = pd.read_parquet(f"{ROOT}/cache/feat_tex.parquet")
Y = labels()
fc = [c for c in F.columns if c.startswith(("col_", "dog_", "gm_", "lv_"))]
tr = F[F.split == "train"]
S = tr.groupby("sample_id")[fc].mean().loc[Y.index]
ids = Y.index.values; y = Y.values

def loso(make, Xdf, per_image=False):
    P = np.zeros_like(y)
    for i, sid in enumerate(ids):
        m = make()
        if per_image:
            msk = tr.sample_id != sid
            m.fit(tr.loc[msk, Xdf].values, Y.loc[tr.sample_id[msk]].values)
            P[i] = m.predict(tr.loc[tr.sample_id == sid, Xdf].values).mean(0)
        else:
            msk = ids != sid
            m.fit(S.loc[msk, Xdf].values, y[msk]); P[i] = m.predict(S.loc[[sid], Xdf].values)[0]
    return fix(P)

print("median baseline", emd(y, fix(np.array([np.median(np.delete(y, i, 0), 0) for i in range(len(y))]))))
sets = {"all": fc, "dog+col": [c for c in fc if c.startswith(("dog", "col"))], "dog": [c for c in fc if c.startswith("dog")],
        "tex": [c for c in fc if not c.startswith("col")]}
for name, cols in sets.items():
    for mn, mk in [("ridge1", lambda: make_pipeline(StandardScaler(), Ridge(1))), ("ridge10", lambda: make_pipeline(StandardScaler(), Ridge(10))),
                   ("ridge30", lambda: make_pipeline(StandardScaler(), Ridge(30))),
                   ("pls2", lambda: make_pipeline(StandardScaler(), PLSRegression(2))), ("pls3", lambda: make_pipeline(StandardScaler(), PLSRegression(3))),
                   ("knn3", lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(3, weights="distance"))),
                   ("knn5", lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(5)))]:
        P = loso(mk, cols); Pi = loso(mk, cols, per_image=True)
        print(f"{name:8s} {mn:8s} soil-level {emd(y,P):6.2f}  image-level {emd(y,Pi):6.2f}")
