import numpy as np, pandas as pd
idx=pd.read_csv('cache/index.csv'); P=pd.read_parquet('cache/particles.parquet')
P=P[P.scale=='coarse'].merge(idx[['img','sample_id']],on='img')
for sid in ['HPC_Muenster_BS6_9_0-10m','HPC_Testfeld Lidl WHV','HPC_Audorfring','H374','H366','H372','H615','H181']:
    g=P[P.sample_id==sid]
    from PIL import Image
    out=[]
    for img,q in g.groupby('img'):
        W,H=Image.open(img).size; A=W*H/16.0  # ppm4 image area mm2 (approx; coarse seg used 8% border crop)
        q=q[q.minor>=4]
        for sf in (1.0,0.88):           # sieve size = sf * minor
            for cr,fd in ((0.6,10),(0.6,20),(0.45,20),(0.75,30)):   # c/b ratio, fine-bed depth mm
                vol=2/3*q.area*cr*q.minor            # mm3, solid
                s=q.minor*sf
                cov=q.area[q.minor>=6.3].sum()
                fine=max(A*0.84-cov,0)*fd*0.65 + 0.15*cov*fd*0.65   # solid volume of <6.3 bed (porosity 35%), small part under stones
                tot=vol[s>=6.3].sum()+fine
                out.append(dict(sf=sf,cr=cr,fd=fd,F63=100-100*vol[s>63].sum()/tot,F20=100-100*vol[s>20].sum()/tot,F6=100*fine/tot,kg=tot*2.65e-6))
    o=pd.DataFrame(out).groupby(['sf','cr','fd']).mean().round(1)
    print(sid); print(o.to_string())
