"""Sorting cue: width of the bright-blob LoG energy spectrum (sd of log10 scale under normalised energy) and blob radius ratio.
Does it track sieve sigma on SandSnap (f45)? Where do the test sands sit?"""
import numpy as np, pandas as pd
R = __import__("os").environ.get("SOIL_ROOT", ".")
T = pd.read_parquet(f"{R}/research/opus5/tiles.parquet")[["tid", "sample", "d50", "sigma_sieve"]]
F = pd.read_parquet(f"{R}/research/opus7/ss_scalespace.parquet").merge(T, on="tid"); X = pd.read_parquet(f"{R}/research/opus7/test_scalespace.parquet")
SIG = np.log10(0.7 * 1.15 ** np.arange(18)); EB = [f"eb{k}" for k in range(18)]
def width(D):
    e = D[EB].values; n = e / e.sum(1, keepdims=True); m = (n * SIG).sum(1); return np.sqrt((n * (SIG - m[:, None]) ** 2).sum(1)), m
D = F[F.tag == "f45"].groupby("sample").mean(numeric_only=True); D["w"], D["m"] = width(D); D["rr"] = np.log10(D.rb_a / D.rb_med)
ok = (D.sigma_sieve > 0.03) & (D.sigma_sieve < 0.4)
for k in ["w", "rr"]:
    print(k, "corr with sieve sigma", np.corrcoef(D[k][ok], D.sigma_sieve[ok])[0, 1].round(2), " partial (|log d50):",
          np.corrcoef(D[k][ok] - np.polyval(np.polyfit(np.log10(D.d50[ok]), D[k][ok], 1), np.log10(D.d50[ok])), D.sigma_sieve[ok])[0, 1].round(2))
print("SandSnap w quantiles", D.w.quantile([.05, .5, .95]).round(3).to_dict(), " rr", D.rr.quantile([.05, .5, .95]).round(3).to_dict())
print("SandSnap sieve sigma vs log d50 corr", np.corrcoef(np.log10(D.d50[ok]), D.sigma_sieve[ok])[0, 1].round(2), np.polyfit(np.log10(D.d50[ok]), D.sigma_sieve[ok], 1).round(3))
G = X[X["add"] == 0].groupby("sample_id").mean(numeric_only=True); G["w"], G["m"] = width(G); G["rr"] = np.log10(G.rb_a / G.rb_med)
print(G[["w", "m", "rr"]].round(3).to_string())
b = np.polyfit(D.w[ok], D.sigma_sieve[ok], 1); print("naive sigma from w:", dict(zip(G.index.str[4:], np.polyval(b, G.w).round(3))))
