import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from common import *
L=labels()
idx=pd.read_csv('cache/index.csv'); P=pd.read_parquet('cache/particles.parquet')
print(P.scale.unique(), P.groupby('scale').minor.describe())
P=P.merge(idx[['img','sample_id','split']],on='img')
# units? check: minor in px at scale -> mm
ppm={'fine':4.0,'coarse':1.0}
P['mm']=P.minor/P.scale.map(ppm); P['amm2']=P.area/P.scale.map(ppm)**2
nimg=idx.groupby('sample_id').img.nunique()
S=[2,6.3,20,63]
rows=[]
for sid,g in P[P.scale=='coarse'].groupby('sample_id'):
    g=g[g.mm>=2]
    r={'sid':sid}
    for nm,w in (('A',g.amm2),('AD',g.amm2*g.mm)):
        tot=w.sum()
        for s in (6.3,20,63): r[f'{nm}_ret{s}']=100*w[g.mm>s].sum()/tot   # % of >2mm material retained on s
    r['cov2']=g.amm2.sum()/nimg[sid]
    rows.append(r)
R=pd.DataFrame(rows).set_index('sid')
# label equivalents: % of >2mm fraction retained on s
for s in ('6.3','20','63'):
    R['lab_ret'+s]=[100*(100-L.loc[i,s])/(100-L.loc[i,'2']) if i in L.index and L.loc[i,'2']<70 else np.nan for i in R.index]
R['F2']=[L.loc[i,'2'] if i in L.index else np.nan for i in R.index]
pd.set_option('display.width',250)
print(R[(R.F2<70)|R.F2.isna()].round(1).to_string())
