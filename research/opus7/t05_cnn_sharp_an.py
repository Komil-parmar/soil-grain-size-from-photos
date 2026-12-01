import numpy as np, pandas as pd
R = __import__("os").environ.get("SOIL_ROOT", ".")
o = pd.read_csv(f"{R}/research/opus7/cnn_c_oof_hf_f45.csv"); T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet").set_index("tid")
s = o.groupby(["sample", "tag"]).ld50px.mean().unstack(); s = 10 ** s / 19.525
s["d50"] = T.groupby("sample").d50.first(); s["site"] = T.groupby("sample").site.first()
f = lambda x: np.sqrt(np.mean(x ** 2))
for tag in ["hf", "f45"]:
    r = np.log10(s[tag] / s.d50); m = (s.d50 > .25) & (s.d50 < .6)
    print(f"{tag}: bias {r.mean():+.3f} rms {f(r):.3f} | 0.25-0.6: bias {r[m].mean():+.3f} rms {f(r[m]):.3f} | slope {np.polyfit(np.log10(s.d50), np.log10(s[tag]),1)[0]:.2f}")
print("f45/hf ratio per sample: median", np.median(s.f45 / s.hf).round(3), "IQR", np.quantile(s.f45 / s.hf, [.25, .75]).round(3))
s.to_csv(f"{R}/research/opus7/cnn_c_oof_hf_f45_samples.csv")
t = pd.read_csv(f"{R}/research/opus7/cnn_c_test_blur.csv"); t["d"] = 10 ** t.ld50px / 19.525
g = t.groupby(["sample_id", "img", "add"]).ld50px.mean().reset_index(); g["d"] = 10 ** g.ld50px / 19.525
print(g.groupby(["sample_id", "add"]).d.apply(lambda x: np.exp(np.log(x).mean())).unstack().round(3))
