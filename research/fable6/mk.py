import pandas as pd, sys
from PIL import Image, ImageDraw
d=pd.read_csv('cache/index.csv')
def mk(sid, out, W=1568, grid=True):
    t=d[d.sample_id==sid].reset_index(drop=True)
    for i,(p,ppm) in enumerate(zip(t.path,t.ppm)):
        im=Image.open(p).convert('RGB')
        s=W/im.size[0]; im2=im.resize((W,int(im.size[1]*s)),Image.LANCZOS)
        dr=ImageDraw.Draw(im2)
        # scale bar 20 mm and 63 mm
        px=ppm*s
        dr.rectangle([20,20,20+63*px,30],fill=(255,0,0)); dr.rectangle([20,36,20+20*px,46],fill=(0,255,0)); dr.rectangle([20,52,20+6.3*px,62],fill=(0,0,255))
        im2.save(f'research/fable6/img/{out}_{i+1}_{t.phone[i][:3]}.jpg',quality=85)
if __name__=='__main__':
    mk(sys.argv[1],sys.argv[2])
