# Combine (A) Cellpose cpsam masks at 9.76 px/mm and (B) a smooth-interior detector; reject clods by interior
# sand-grain texture (clods have the matrix texture, stones are smooth). Each object is assigned whole to a size
# class by its equivalent-ellipse minor axis (~ intermediate axis ~ sieve size for a particle lying flat).
import cv2, glob, os, sys, numpy as np, json
from skimage.measure import regionprops, label as sklabel
D = 'Test_All_Photos/Test_All_Photos/'
PPM = 19.525 / 2
fs = sorted(glob.glob(D + 'iPhone*16_HPC_*'))
fs = [f for f in fs if 'BS6-3' not in f and (len(sys.argv) < 2 or sys.argv[1] in f)]
def disc(dmm):
    r = max(1, int(round(dmm * PPM / 2)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
res = []
for f in fs:
    k = os.path.basename(f)[:-4]
    im = cv2.imdecode(np.fromfile(f, 'uint8'), 1)
    a = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]; b = lab[..., 2] - 128; aa = lab[..., 1] - 128
    med = np.median(L[::8, ::8])
    Ls = cv2.GaussianBlur(L, (0, 0), 15); bs = cv2.GaussianBlur(b, (0, 0), 15)
    tray = ((Ls > 0.75 * med) & (bs > -4)).astype(np.uint8)
    tray = cv2.morphologyEx(tray, cv2.MORPH_OPEN, disc(10))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(tray)
    tray = (lbl == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    tray = cv2.erode(tray, disc(12))  # drop ~6 mm rim (tray wall shadow)
    T_ = cv2.GaussianBlur(np.abs(cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 2.0)), (0, 0), 1.5)
    T = T_ / (cv2.GaussianBlur(L, (0, 0), 2.0) + 1)
    Tq = cv2.resize(T, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    Tm = cv2.resize(cv2.medianBlur((np.clip(Tq / Tq.max(), 0, 1) * 255).astype(np.uint8), 37).astype(np.float32) / 255 * Tq.max(),
                    (a.shape[1], a.shape[0]))
    rT = T / (Tm + 1e-6)
    q = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = np.dstack([cv2.medianBlur(np.clip(q[..., c], 0, 255).astype(np.uint8), 37) for c in range(3)]).astype(np.float32)
    bg = cv2.resize(bg, (a.shape[1], a.shape[0]))
    dE = np.sqrt((L - bg[..., 0]) ** 2 + 2 * (lab[..., 1] - bg[..., 1]) ** 2 + 2 * (lab[..., 2] - bg[..., 2]) ** 2)
    # candidate objects
    objs = []
    mp = f'research/gravel/masks/{k}.npz'
    cp = np.load(mp)['m'] if os.path.exists(mp) else np.zeros(L.shape, np.int32)
    sm = ((rT < 0.55) & (tray > 0)).astype(np.uint8)
    sm = cv2.morphologyEx(sm, cv2.MORPH_CLOSE, disc(0.4))
    sm = cv2.morphologyEx(sm, cv2.MORPH_OPEN, disc(1.0))
    sml = sklabel(sm)
    rows = []
    for src, lab_img in (('cp', cp), ('sm', sml)):
        for r in regionprops(lab_img):
            minor = r.minor_axis_length / PPM
            if minor < 1.8: continue
            sl = r.slice; m = r.image
            rr = rT[sl][m]; ee = dE[sl][m]; tt = tray[sl][m]
            if tt.mean() < 0.5: continue
            rows.append(dict(src=src, minor=minor, area=r.area, rT=float(np.median(rr)), dE=float(np.median(ee)),
                             sl=sl, m=m))
    # stone if smooth interior (rT median < 0.75) or strongly distinct colour (dE>25 and rT<1.0)
    acc = np.zeros(L.shape, np.uint8)      # 1 = stone >2, 2 = stone >6.3, 3 = >20
    rej = np.zeros(L.shape, np.uint8)
    for o in rows:
        stone = (o['rT'] < 0.75) or (o['dE'] > 25 and o['rT'] < 1.0)
        cls = 1 + (o['minor'] >= 6.3) + (o['minor'] >= 20)
        tgt = acc if stone else rej
        v = tgt[o['sl']]; v[o['m']] = np.maximum(v[o['m']], cls if o['minor'] >= 2.0 else 0)
    acc = acc * tray; rej = rej * tray * (acc == 0)
    A = tray.sum()
    out = dict(k=k, tray_mm2=float(A / PPM ** 2), n_cp=int(cp.max()),
               stone_gt2=float((acc >= 1).sum() / A), stone_gt6_3=float((acc >= 2).sum() / A), stone_gt20=float((acc >= 3).sum() / A),
               rej_gt2=float((rej >= 1).sum() / A), rej_gt6_3=float((rej >= 2).sum() / A))
    # band profile: stone>2 fraction by tenths of the long axis
    ys = np.array_split(np.arange(L.shape[0]), 10)
    out['prof'] = [round(float((acc[y] >= 1).sum() / max(1, tray[y].sum())), 4) for y in ys]
    res.append(out); print(json.dumps(out), flush=True)
    ov = a.copy()
    for val, col in ((1, (0, 255, 0)), (2, (0, 0, 255)), (3, (255, 0, 255))):
        mm = acc == val; ov[mm] = (0.45 * ov[mm] + 0.55 * np.array(col)).astype(np.uint8)
    mm = rej >= 1; ov[mm] = (0.5 * ov[mm] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    cnt, _ = cv2.findContours(tray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnt, -1, (255, 0, 0), 3)
    cv2.imwrite(f'research/gravel/ov/{k}_ov.jpg', ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
import pandas as pd
pd.DataFrame(res).to_csv('research/gravel/area_frac.csv' if len(sys.argv) < 2 else 'research/gravel/area_frac_test.csv', index=False)
