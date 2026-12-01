"""Split-half reliability of O within SandSnap samples (are O's sample-to-sample differences reproducible?)"""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from common5 import *
from s04_O import load_particles
T = pd.read_parquet(f"{O5}/tiles.parquet"); lab = T.groupby("sample").d50.first()
P = load_particles("hf"); rng = np.random.default_rng(1); rows = []
for si, g in P.groupby("sample"):
    c = g.cid.unique()
    if len(c) < 8: continue
    for rep in range(5):
        rng.shuffle(c); a, b = set(c[: len(c) // 2]), set(c[len(c) // 2:])
        ga, gb = g[g.cid.isin(a)], g[g.cid.isin(b)]
        ma = ofit(ga.minor, ga.area, nmin=8)[0]; mb = ofit(gb.minor, gb.area, nmin=8)[0]
        rows.append(dict(sample=si, rep=rep, a=ma, b=mb, d50=lab[si]))
D = pd.DataFrame(rows).dropna(); D = D[D.d50 >= 0.235]
r = D.groupby("rep").apply(lambda q: np.corrcoef(q.a, q.b)[0, 1]).mean()
print(f"n samples {D['sample'].nunique()}  split-half corr of O (d50>=0.235): {r:.2f}  -> full-sample reliability {2*r/(1+r):.2f}")
print("sd of split-half difference (log10): %.3f ; between-sample sd of O (log10): %.3f" % ((D.a - D.b).std() / np.sqrt(2), D.groupby('sample').a.mean().std()))
