# Classical stone detector on full trays at ~9.76 px/mm (native/2).
# Stone = smooth interior (low sand-grain-scale texture vs the matrix) and/or distinct colour/brightness,
# then morphological opening with a disc of diameter d -> area of objects whose minor width exceeds d.
import cv2, glob, os, sys, numpy as np, json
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
    L = lab[..., 0]
    # tray mask: bright, not blue
    b = lab[..., 2] - 128
    small = cv2.resize(L, None, fx=0.1, fy=0.1)
    med = np.median(small)
    Ls = cv2.GaussianBlur(L, (0, 0), 15); bs = cv2.GaussianBlur(b, (0, 0), 15)
    tray = ((Ls > 0.6 * med) & (bs > -8)).astype(np.uint8)
    tray = cv2.morphologyEx(tray, cv2.MORPH_OPEN, disc(10))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(tray)
    tray = (lbl == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    tray = cv2.morphologyEx(tray, cv2.MORPH_CLOSE, disc(30))
    tray = cv2.erode(tray, disc(8))  # drop 4 mm rim
    # local background (15 mm median, computed at 1/4 scale)
    q = cv2.resize(lab, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    bg = np.dstack([cv2.medianBlur(np.clip(q[..., c], 0, 255).astype(np.uint8), 37) for c in range(3)]).astype(np.float32)
    bg = cv2.resize(bg, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    dL = (L - bg[..., 0]) / (bg[..., 0] + 1) * 100           # % brightness deviation
    dC = np.sqrt((lab[..., 1] - bg[..., 1]) ** 2 + (lab[..., 2] - bg[..., 2]) ** 2)
    # fine texture: |DoG(1,2 px)| smoothed, relative to local brightness
    g1 = cv2.GaussianBlur(L, (0, 0), 1.0); g2 = cv2.GaussianBlur(L, (0, 0), 2.0)
    T = cv2.GaussianBlur(np.abs(g1 - g2), (0, 0), 2.0) / (cv2.GaussianBlur(L, (0, 0), 2.0) + 1)
    Tq = cv2.resize(T, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    Tm = cv2.resize(cv2.blur(Tq, (37, 37)), (a.shape[1], a.shape[0]))
    rT = T / (Tm + 1e-6)
    out = dict(k=k, tray_mm2=float(tray.sum() / PPM ** 2))
    masks = {}
    for name, cand in [
        ('smooth_strict', (rT < 0.45)),
        ('smooth', (rT < 0.55)),
        ('smooth_loose', (rT < 0.65)),
        ('smooth_or_distinct', (rT < 0.55) | ((np.abs(dL) > 18) & (rT < 0.9)) | ((dC > 10) & (rT < 0.9))),
    ]:
        c = (cand & (tray > 0)).astype(np.uint8)
        c = cv2.morphologyEx(c, cv2.MORPH_CLOSE, disc(0.4))
        for d in (2.0, 6.3, 20.0):
            o = cv2.morphologyEx(c, cv2.MORPH_OPEN, disc(d * 0.9))
            o = cv2.dilate(o, disc(0.4)) & c  # recover a rim lost to blur
            out[f'{name}_gt{d}'] = float((o & tray).sum() / tray.sum())
            masks[(name, d)] = o
    res.append(out)
    print(json.dumps(out), flush=True)
    # overlay at ~5 px/mm: green = >2 mm (smooth), red = >6.3 mm, blue rim = tray edge
    ov = a.copy()
    m2 = masks[('smooth', 2.0)] > 0; m6 = masks[('smooth', 6.3)] > 0
    m2d = masks[('smooth_or_distinct', 2.0)] > 0
    ov[m2d & ~m2] = (0.5 * ov[m2d & ~m2] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)
    ov[m2] = (0.4 * ov[m2] + 0.6 * np.array([0, 255, 0])).astype(np.uint8)
    ov[m6] = (0.4 * ov[m6] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
    cnt, _ = cv2.findContours(tray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnt, -1, (255, 0, 0), 4)
    cv2.imwrite(f'research/gravel/ov/{k}_ov.jpg', ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
import pandas as pd
pd.DataFrame(res).to_csv('research/gravel/area_frac.csv' if len(sys.argv) < 2 else 'research/gravel/area_frac_test.csv', index=False)
