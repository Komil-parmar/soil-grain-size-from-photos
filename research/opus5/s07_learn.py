"""Learned per-sample estimators of log10 d50 and sigma on SandSnap (test regime), grouped CV by sample, compared with O.
Features: Cellpose size-distribution (from the estimator-O segmentation) + texture/granulometry (s03).
Test sands: same features from research/me/particles_dense.parquet (30 crops/photo, identical Cellpose path) and
tex_test.parquet, per photo -> median over photos."""
import sys, functools, numpy as np, pandas as pd, warnings
print = functools.partial(print, flush=True)
warnings.filterwarnings("ignore")
from sklearn.linear_model import RidgeCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from common5 import *
from s04_O import load_particles
TAG = "hf"; CA = 36.0   # crop area mm^2 (6x6 mm)
DS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6]

def cp_feats(g):
    """g: particles of one sample/photo with columns cid, area, minor"""
    nc = g.cid.nunique(); g = g[g.area.notna()]; x = np.log10(g.minor.values); a = g.area.values; o = {}
    o["dens"] = np.log10(len(g) / (nc * CA) + 1e-3); o["dens_fl"] = np.log10((x > L).sum() / (nc * CA) + 1e-3)
    o["cover"] = a.sum() / (nc * CA)
    for d in DS: o[f"cov{d}"] = a[x > np.log10(d)].sum() / (nc * CA)
    if len(g) >= 5:
        for q in [0.1, 0.25, 0.5, 0.75, 0.9]: o[f"aq{q}"] = wq(x, a, q)
        o["nq50"] = np.median(x); o["nq90"] = np.quantile(x, 0.9)
    mu, s, n = ofit(g.minor, g.area); o["mu"] = mu; o["s"] = s; o["n_fl"] = n
    return o

TEX = None
def tex_cols(df):
    return [c for c in df.columns if c.startswith(("ac", "psd", "log", "op", "cl")) or c in ("r90", "r99", "hf", "mf", "gstd")]

if __name__ == "__main__":
    T = pd.read_parquet(f"{O5}/tiles.parquet")
    P = load_particles(TAG)
    lab = T.groupby("sample").agg(site=("site", "first"), d50=("d50", "first"), sig=("sigma_sieve", "first"))
    CF = pd.DataFrame({si: cp_feats(g) for si, g in P.groupby("sample")}).T
    X = pd.read_parquet(f"{O5}/tex_ss.parquet"); X = X[X.tag == TAG].merge(T[["tid", "sample"]], on="tid")
    tc = tex_cols(X); TF = X.groupby("sample")[tc].median()
    for c in [c for c in tc if c.startswith("ac")]: TF[c] = np.log10(TF[c])
    D = lab.join(CF, how="inner").join(TF, how="inner")
    D["y"] = np.log10(D.d50); D["O"] = K * 10 ** D.mu.astype(float)
    D["gpc"] = 10 ** D.dens_fl.astype(float) * CA
    fz = pd.read_csv(f"{R}/research/fable5/ss_samples_features.csv", index_col=0)[["dist", "r99", "chroma"]].add_prefix("fz_")
    D["key"] = [f"{st.replace('tiles_20210823_set1', 'set1')}_{round(d, 4)}" for st, d in zip(D.site, D.d50)]
    D = D.join(fz, on="key")
    VALID = len(sys.argv) > 1 and sys.argv[1] == "valid"
    if VALID: D = D[(D.gpc >= 3) & D.mu.notna()]   # O's working regime (test sands: 5-34 grains >0.2 mm per crop)
    # ---- test
    Pt = pd.read_parquet(f"{R}/research/me/particles_dense.parquet"); Pt["cid"] = Pt.img + Pt.crop.astype(str)
    CFt = pd.DataFrame({im: dict(sample_id=g.sample_id.iloc[0], **cp_feats(g)) for im, g in Pt.groupby("img")}).T
    Xt = pd.read_parquet(f"{O5}/tex_test.parquet"); TFt = Xt.groupby("img")[tc].median()
    for c in [c for c in tc if c.startswith("ac")]: TFt[c] = np.log10(TFt[c])
    Dt = CFt.join(TFt, how="inner")
    cpc = [c for c in CF.columns if c not in ("n_fl",)]
    sets = {"cellpose": cpc, "texture": tc, "both": cpc + tc,
            "cp_small": ["aq0.25", "aq0.5", "aq0.75", "aq0.9", "dens", "dens_fl", "cover", "cov0.2", "cov0.3"],
            "tex_small": ["ac0.5", "ac0.35", "ac0.2", "logpeak", "op_med", "cl_med", "r99", "hf"],
            "O_lin": ["mu", "s"], "O_lin4": ["mu", "s", "dens_fl", "cover"]}
    models = {"ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
              "pls2": lambda: make_pipeline(StandardScaler(), PLSRegression(2)),
              "gbm": lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=5, l2_regularization=1.0),
              "rf": lambda: RandomForestRegressor(300, min_samples_leaf=3, max_features=0.33, random_state=0, n_jobs=4)}
    for c in D.columns:
        if c not in ("site", "key"): D[c] = D[c].astype(float)
    for c in Dt.columns:
        if c != "sample_id": Dt[c] = Dt[c].astype(float)
    D = D.replace([np.inf, -np.inf], np.nan); Dt = Dt.replace([np.inf, -np.inf], np.nan)
    med = D.median(numeric_only=True).fillna(0)
    res = {}; groups = D.index.values; pd.set_option("display.width", 250)
    def ev(pred, mask):
        e = pred[mask] - D.y[mask]; return np.sqrt(np.mean(e ** 2)), np.mean(e)
    mid = ((D.d50 >= 0.25) & (D.d50 < 0.35)).values; work = ((D.d50 >= 0.22) & (D.d50 < 0.55)).values; okO = D.O.notna().values
    print(f"n samples {len(D)}; test photos {len(Dt)}")
    eO = np.log10(D.O) - D.y
    tl = (D.fz_dist <= D.fz_dist.quantile(0.33)).values
    print(f"O test-like third: n={(okO&tl).sum()} rms {np.sqrt(np.nanmean(eO[okO&tl]**2)):.4f} bias {np.nanmean(eO[okO&tl]):+.4f}")
    print(f"O              : all-ok n={okO.sum()} rms {np.sqrt(np.nanmean(eO[okO]**2)):.4f} bias {np.nanmean(eO[okO]):+.4f} | mid(.25-.35) n={(okO&mid).sum()} rms {np.sqrt(np.nanmean(eO[okO&mid]**2)):.4f} bias {np.nanmean(eO[okO&mid]):+.4f}")
    rows = []
    for sn, cols in sets.items():
        Xa = D[cols].fillna(med[cols]).fillna(0).values
        for mn, mk in models.items():
            pred = np.zeros(len(D)); spred = np.zeros(len(D))
            cv = LeaveOneGroupOut() if mn in ("ridge", "pls2") else GroupKFold(10)
            for tr, va in cv.split(Xa, D.y, groups):
                pred[va] = np.ravel(mk().fit(Xa[tr], D.y.values[tr]).predict(Xa[va]))
            tl = (D.fz_dist <= D.fz_dist.quantile(0.33)).values; r_tl, b_tl = ev(pred, tl)
            r_all, b_all = ev(pred, np.ones(len(D), bool)); r_mid, b_mid = ev(pred, mid); r_okO, _ = ev(pred, okO); r_okmid, _ = ev(pred, okO & mid)
            m = mk().fit(Xa, D.y.values); Xt_ = Dt[cols].fillna(med[cols]).fillna(0).values; pt = np.ravel(m.predict(Xt_))
            res[(sn, mn)] = (pred, pt)
            rows.append(dict(set=sn, model=mn, rms_all=r_all, rms_mid=r_mid, bias_mid=b_mid, rms_on_Ook=r_okO, rms_mid_Ook=r_okmid, rms_testlike=r_tl, bias_testlike=b_tl,
                             **{s[4:16]: round(10 ** np.median(pt[Dt.sample_id.values == s]), 3) for s in sorted(Dt.sample_id.unique())}))
    Rr = pd.DataFrame(rows); print(Rr.round(4).to_string())
    Rr.to_csv(f"{O5}/learn_results{'_valid' if VALID else ''}.csv", index=False)
    pd.to_pickle(dict(D=D, Dt=Dt, res=res, sets=sets), f"{O5}/learn_state{'_valid' if VALID else ''}.pkl")
