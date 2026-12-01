"""Rescale every photo to a common physical resolution (PPM_TARGET px/mm) and build an index."""
import os, re, sys, glob, unicodedata
import pandas as pd
from PIL import Image, ImageOps
from concurrent.futures import ProcessPoolExecutor
Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PPM_TARGET = 4.0  # train photos are only ~4.6 px/mm after the host downscaled them
OUT = os.path.join(ROOT, "cache", f"ppm{int(PPM_TARGET)}")
# (ppm at native resolution, native long side) from ppm_updated.csv. Released train photos are
# downscaled versions, so the effective ppm is rescaled by actual_long_side / native_long_side.
PPM = {"Motorola_Edge_60_fusion": (12.465, 4096), "Motorola_Edge": (11.492, 4000), "Samsung_A52": (26.33, 9248),
       "iPhone14": (13.942, 4032), "iPhone16": (19.525, 5712), "iPhone_16": (19.525, 5712)}
TEST_IDS = pd.read_csv(os.path.join(ROOT, "sample_submission.csv")).sample_id.tolist()

def norm(s):
    s = unicodedata.normalize("NFC", s).replace("ü", "ue").replace(",", "_")
    return re.sub(r"[^a-z0-9]", "", s.lower())

def parse(path, split):
    fn = os.path.basename(path)
    for ph in sorted(PPM, key=len, reverse=True):
        if fn.startswith(ph + "_"):
            rest = fn[len(ph) + 1:]
            break
    else:
        raise ValueError(fn)
    if split == "train":
        sid = re.match(r"([A-Z]\d+)", rest).group(1)
    else:
        key = norm(re.sub(r"( \(\d+\))?\.jpg$", "", rest, flags=re.I))
        m = [t for t in TEST_IDS if norm(t) == key]
        assert len(m) == 1, (fn, key)
        sid = m[0]
    ppm0, long0 = PPM[ph]
    ppm = ppm0 * max(Image.open(path).size) / long0
    return dict(path=path, split=split, phone=ph.replace("iPhone_16", "iPhone16"), ppm=ppm, sample_id=sid)

def work(r):
    out = os.path.join(OUT, r["split"] + "_" + norm(os.path.basename(r["path"])) + ".png")
    if not os.path.exists(out):
        im = ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB")
        s = PPM_TARGET / r["ppm"]
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(out)
    return out

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows = [parse(p, "train") for p in glob.glob(os.path.join(ROOT, "Training-All_Photos_updated", "**", "*.jpg"), recursive=True)]
    rows += [parse(p, "test") for p in glob.glob(os.path.join(ROOT, "Test_All_Photos", "**", "*.*"), recursive=True)]
    with ProcessPoolExecutor(8) as ex:
        outs = list(ex.map(work, rows))
    df = pd.DataFrame(rows); df["img"] = outs
    df.to_csv(os.path.join(ROOT, "cache", "index.csv"), index=False)
    print(df.groupby(["split", "phone"]).size()); print(df.groupby("sample_id").size().to_string())
