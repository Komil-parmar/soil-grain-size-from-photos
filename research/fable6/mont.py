import pandas as pd, sys, numpy as np
from PIL import Image, ImageDraw
d=pd.read_csv('cache/index.csv')
L=pd.read_csv('Training_labels_updated.csv').set_index('sample_id')
def tile(sid, k=0, mm=(120,90), up=3, phone=None):
    t=d[d.sample_id==sid]
    if phone: t=t[t.phone.str.contains(phone)]
    t=t.reset_index(drop=True); r=t.iloc[k%len(t)]
    im=Image.open(r.img).convert('RGB'); W,H=im.size
    w,h=mm[0]*4,mm[1]*4
    x0=max(0,(W-w)//2); y0=max(0,(H-h)//2)
    c=im.crop((x0,y0,x0+w,y0+h)).resize((w*up//2,h*up//2),Image.LANCZOS)
    dr=ImageDraw.Draw(c)
    lab=sid[:14]+' '+r.phone[:4]
    if sid in L.index: lab+=' f%.0f s%.0f g2:%.0f g6:%.0f g20:%.0f'%(L.loc[sid,'0.063'],L.loc[sid,'0.2'],L.loc[sid,'2'],L.loc[sid,'6.3'],L.loc[sid,'20'])
    dr.rectangle([0,0,c.size[0],14],fill=(0,0,0)); dr.text((2,1),lab,fill=(255,255,0))
    dr.rectangle([2,18,2+20*4*up/2,22],fill=(0,255,0))
    return c
def mont(specs,out,cols=3,**kw):
    ts=[tile(*s,**kw) if isinstance(s,tuple) else tile(s,**kw) for s in specs]
    w,h=ts[0].size; rows=(len(ts)+cols-1)//cols
    M=Image.new('RGB',(w*cols,h*rows))
    for i,t in enumerate(ts): M.paste(t,((i%cols)*w,(i//cols)*h))
    M.save(out,quality=88); print(M.size)
if __name__=='__main__':
    mont([('HPC_Audorfring',0),('HPC_Audorfring',2),('H037',0),('H038',0),('G190',0),('H126',0),('H405',0),('H668',0),('H617',0),('H030',0),('H637',0),('H374',0)],'research/fable6/img/cmp_aud.jpg',cols=3,mm=(120,90),up=3)
