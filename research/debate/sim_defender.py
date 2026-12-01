# Defender check of codex12 3%-finer hedge. Independent, simplified Monte Carlo.
import sys, numpy as np, pandas as pd
from scipy.stats import norm
R = __import__("os").environ.get("SOIL_ROOT", ".") + "/"
sys.path.insert(0, R + "src"); from common import W, COLS
rd = lambda f: pd.read_csv(R + f).set_index("sample_id")[COLS].values.astype(float)
v13, v9, v8, sk = rd("submission_v13_local.csv"), rd("submission_v9_coarser_sand.csv"), rd("submission_v8_balanced.csv"), rd("research/codex12/candidate_skeptic.csv")
SANDS = [3, 4, 5, 6, 7, 8]; SITE = np.array([0, 0, 1, 1, 1, 1]); LIDL = 9; BS63 = 0
L2, L63 = np.log10(0.2), np.log10(0.63)
def fit(row):
    a, b = row[3], row[6]; z1 = norm.ppf((row[4]-a)/(b-a)); z2 = norm.ppf((row[5]-a)/(b-a))
    w = (L63-L2)/(z2-z1); return L2 - z1*w, w
def shifted(row, dl):  # move sand-band d50 by dl log10, keep F063/F2
    mu, w = fit(row); r = row.copy(); a, b = row[3], row[6]
    r[4] = a + (b-a)*norm.cdf((L2-mu-dl)/w); r[5] = a + (b-a)*norm.cdf((L63-mu-dl)/w); return r
def truth_rows(base, mu, w):  # base (11,), mu,w (N,) -> (N,11)
    T = np.repeat(base[None], len(mu), 0); a, b = base[3], base[6]
    T[:, 4] = a + (b-a)*norm.cdf((L2-mu)/w); T[:, 5] = a + (b-a)*norm.cdf((L63-mu)/w); return T
def emdr(T, p): return (np.abs(T[:, :10]-p[None, :10])*W).sum(1)

def run(sd_sh=0.06, sd_site=0.03, sd_loc=0.06, c=0.0, wmean=0.235, wsd=0.035, lidl=True, cond=True, N=400000, seed=0, cands=None):
    rng = np.random.default_rng(seed)
    S = rng.normal(c, sd_sh, N); site = rng.normal(0, sd_site, (N, 2))
    wsh = rng.normal(wmean, wsd, N)               # shared lab/region width
    files = {k: [] for k in cands}; v9e = []
    for j, i in enumerate(SANDS):
        mu0, _ = fit(v13[i]); mu = mu0 + S + site[:, SITE[j]] + rng.normal(0, sd_loc, N)
        w = np.clip(wsh + rng.normal(0, 0.02, N), 0.10, 0.45)
        T = truth_rows(v13[i], mu, w)
        T[:, 3] += rng.normal(0, 1.0, N)               # fines noise (same for all files)
        for k, f in cands.items(): files[k].append(emdr(T, f[i]))
        v9e.append(emdr(T, v9[i]))
    if lidl:  # Lidl truth: somewhere between v13 and v9 rows, plus noise
        t = rng.normal(0.3, 0.6, N)[:, None]; TL = v13[LIDL][None] + t*(v9[LIDL]-v13[LIDL])[None] + rng.normal(0, 3, (N, 11))
        for k, f in cands.items(): files[k].append(emdr(TL, f[LIDL]))
        v9e.append(emdr(TL, v9[LIDL]))
    n = len(v9e); m9 = sum(v9e)/n
    wt = np.ones(N)
    if cond:  # v8/v9 public contrast on BS6-3: EMD(v9)-EMD(v8) = 0.51
        mu0, _ = fit(v13[BS63]); mu = mu0 + S + site[:, 0] + rng.normal(0, sd_loc, N)
        T = truth_rows(v13[BS63], mu, np.clip(wsh + rng.normal(0, 0.02, N), 0.10, 0.45))
        d = emdr(T, v9[BS63]) - emdr(T, v8[BS63]); wt = np.exp(-0.5*((d-0.51)/0.05)**2)
    wt = wt/wt.sum(); ess = 1/np.sum(wt**2)
    out = {}
    base = None
    for k in cands:
        mk = sum(files[k])/n; pair = np.minimum(mk, m9)
        out[k] = (np.sum(wt*mk), np.sum(wt*pair), pair)
    b = out["v13"][2]
    res = {}
    for k in cands:
        dlt = b - out[k][2]; g = np.sum(wt*dlt); se = np.sqrt(np.sum(wt*(dlt-g)**2)/ess)
        res[k] = (round(out[k][0], 3), round(out[k][1], 3), round(g, 3), round(se, 3))
    pS = np.sum(wt*S); return res, round(ess), round(pS, 4)

cands = {"v13": v13, "skeptic": sk}
for dl in (-0.0132, -0.0066, 0.0066):   # 3% finer, 1.5% finer, 1.5% coarser
    f = v13.copy()
    for i in SANDS: f[i] = shifted(v13[i], dl)
    cands[f"shift{dl:+.4f}"] = f
print("check skeptic ~ shift-0.0132 max abs diff:", np.abs(cands["shift-0.0132"][SANDS]-sk[SANDS]).max().round(2))
for i in SANDS: print(i, "v13 mu/w", np.round(fit(v13[i]), 3), "v9", np.round(fit(v9[i]), 3), "d50 ratio", round(10**(fit(v9[i])[0]-fit(v13[i])[0]), 3))
mu0, w0 = fit(v13[0]); print("BS6-3 v13 d50", round(10**mu0, 3), "v8", round(10**fit(v8[0])[0], 3), "v9", round(10**fit(v9[0])[0], 3))
scen = [
 ("A skeptic-like: sh.06 site.03 loc.06, narrow", dict()),
 ("B same, broad w0.29", dict(wmean=0.29)),
 ("C no conditioning", dict(cond=False)),
 ("D no Lidl noise", dict(lidl=False)),
 ("E sh.03", dict(sd_sh=0.03)),
 ("F sh.015 (measured transfer +-) site.03", dict(sd_sh=0.015)),
 ("G sh0 site0 loc.09", dict(sd_sh=0, sd_site=0, sd_loc=0.09)),
 ("H center +0.008 (Opus7 coarser than v13)", dict(c=0.008)),
 ("I center +0.015 (BS6-3 line branch)", dict(c=0.015)),
 ("J center -0.015", dict(c=-0.015)),
]
for name, kw in scen:
    for seed in (1, 2):
        res, ess, pS = run(cands=cands, seed=seed, **kw)
        print(f"{name} seed{seed} ESS={ess} postS={pS}")
        for k, v in res.items(): print(f"   {k:14s} alone={v[0]:.3f} pair={v[1]:.3f} gain={v[2]:+.3f} se={v[3]:.3f}")
