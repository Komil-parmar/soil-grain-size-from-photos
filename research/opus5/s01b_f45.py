"""Fixed 0.45 px blur variant (coordinator / fable5: r99 edge-sharpness match needs ~0.44 px). Same resample + JPEG q92 as s01."""
import numpy as np, pandas as pd
from PIL import Image
from multiprocessing import Pool
from s01_prep import jpeg, blur, R, O5

def work(r):
    im = Image.open(f"{R}/{r['path']}").convert("RGB"); z = r["z"]
    a0 = np.asarray(im.resize((round(im.width / z), round(im.height / z)), Image.LANCZOS) if abs(z - 1) > 0.01 else im, np.float32)
    Image.fromarray(jpeg(blur(a0, 0.45))).save(f"{O5}/deg/{r['tid']}_f45.png")

if __name__ == "__main__":
    T = pd.read_parquet(f"{O5}/tiles.parquet")
    with Pool(4) as p: p.map(work, T[["tid", "path", "z"]].to_dict("records"), chunksize=8)
    print("done")
