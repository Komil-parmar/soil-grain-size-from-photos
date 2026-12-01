import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd
from common import *
L=labels()
seg=pd.read_parquet('cache/feat_seg.parquet'); tex=pd.read_parquet('cache/feat_tex.parquet')
meta=['path','split','phone','ppm','sample_id','img']
f=seg.merge(tex.drop(columns=['split','phone','ppm','sample_id','img']),on='path')
num=[c for c in f.columns if c not in meta]
g=f.groupby(['split','sample_id'])[num].mean().reset_index()
tr=g[g.split=='train'].set_index('sample_id'); te=g[g.split=='test'].set_index('sample_id')
Y=L.loc[tr.index].values
sets={
 'segcov':[c for c in num if 'cov_gt' in c],
 'coarsecov':[c for c in num if c.startswith('coarse_cov_gt')]+['fine_cov_gt2','fine_cov_gt4','fine_cov_gt1'],
 'tex_nocol':[c for c in num if c.startswith(('dog','gm','lv'))],
 'all_nocol':[c for c in num if not c.startswith('col')],
}
def knn(Xa,Ya,Xq,k):
    mu,sd=Xa.mean(0),Xa.std(0)+1e-9
    D=np.linalg.norm((Xa-mu)/sd-(Xq-mu)/sd,axis=1); o=np.argsort(D)[:k]
    w=1/(D[o]+1e-6); return (Ya[o]*w[:,None]).sum(0)/w.sum(), o, D[o]
res={}
for name,cols in sets.items():
    X=tr[cols].values
    for k in (1,2,3):
        P=[]; NN=[]
        for i in range(len(X)):
            m=np.arange(len(X))!=i
            p,o,_=knn(X[m],Y[m],X[i],k); P.append(p); NN.append(tr.index[m][o[0]])
        e=emd_rows(Y,np.array(P)); res[(name,k)]=e
        print(name,k,'mean %.1f median %.1f'%(e.mean(),np.median(e)))
        if k==1: nn1=NN
    if name in('segcov','all_nocol'):
        e=res[(name,1)]
        print(pd.DataFrame({'nn':nn1,'emd1':e.round(0),'emd3':res[(name,3)].round(0),'F063':Y[:,3],'F2':Y[:,6],'F20':Y[:,8]},index=tr.index).to_string())
    # test neighbours
    for s in te.index:
        if any(t in s for t in ('Audorf','Muenster','Lidl')):
            p,o,d=knn(X,Y,te.loc[s,cols].values.astype(float),3)
            print('  TEST',s[:16],[(tr.index[j],round(float(dd),1)) for j,dd in zip(o,d)],'typ train nn dist %.1f'%np.median([knn(X[np.arange(len(X))!=i],Y[np.arange(len(X))!=i],X[i],1)[2][0] for i in range(len(X))]))
# baseline: median
print('median baseline',emd_rows(Y,np.tile(np.median(Y,0),(len(Y),1))).mean())
print(te.loc[[s for s in te.index if any(t in s for t in ('Audorf','Muenster','Lidl'))],[c for c in num if 'coarse_cov_gt' in c or c in('fine_cov_gt1','fine_cov_gt2','fine_cov_gt4','fine_cov_gt6.3')]].round(2).T.to_string())
print(tr[[c for c in num if 'coarse_cov_gt' in c or c in('fine_cov_gt1','fine_cov_gt2','fine_cov_gt4','fine_cov_gt6.3')]].round(2).to_string())
