import os, pandas as pd
from PIL import Image, ImageDraw
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
idx = pd.read_csv(os.path.join(ROOT, "cache", "index.csv"))
lab = pd.read_csv(os.path.join(ROOT, "Training_labels_updated.csv")).set_index("sample_id")
C = 500  # 62.5 mm crop
for split in ["train", "test"]:
    g = idx[idx.split == split].groupby("sample_id").first().reset_index()
    n = len(g); cols = 6; rows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * C, rows * (C + 30)), "white"); d = ImageDraw.Draw(sheet)
    for k, r in g.iterrows():
        im = Image.open(r.img); w, h = im.size
        im = im.crop((w // 2 - C // 2, h // 2 - C // 2, w // 2 + C // 2, h // 2 + C // 2))
        x, y = (k % cols) * C, (k // cols) * (C + 30)
        sheet.paste(im, (x, y + 30))
        t = r.sample_id[:24]
        if split == "train":
            L = lab.loc[r.sample_id]; t += f" <.063:{L['0.063']:.0f} <2:{L['2']:.0f} <20:{L['20']:.0f}"
        d.text((x + 4, y + 8), t, fill="black")
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(os.path.join(ROOT, "cache", f"contact_{split}.jpg"), quality=85)
