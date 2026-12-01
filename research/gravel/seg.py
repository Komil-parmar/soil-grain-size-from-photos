# Cellpose cpsam on full-tray private-sand photos at ~9.76 px/mm (native/2). Saves label masks.
import cv2, glob, os, numpy as np, time
from cellpose import models
D = 'Test_All_Photos/Test_All_Photos/'
fs = sorted(glob.glob(D + 'iPhone*16_HPC_*'))
fs = [f for f in fs if 'BS6-3' not in f]
model = models.CellposeModel(gpu=True)
for f in fs:
    k = os.path.basename(f)[:-4]
    out = f'research/gravel/masks/{k}.npz'
    if os.path.exists(out): continue
    t = time.time()
    im = cv2.imdecode(np.fromfile(f, 'uint8'), 1)
    a = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    m = model.eval(a[:, :, ::-1], diameter=None, batch_size=16)[0]
    np.savez_compressed(out, m=m.astype(np.int32))
    print(k, m.max(), round(time.time() - t, 1), flush=True)
