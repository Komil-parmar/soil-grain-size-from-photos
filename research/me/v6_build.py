"""v6 = v5 with (a) sand d50 = geomean(Codex Bayes3 posterior median, Opus5 learned estimate) and
(b) sand sigma unchanged from v5 (sorting evidence conflicts: H616 band fit 0.20 vs borehole prior 0.25; v5 sits between).
KK 9-4 keeps its v5 width (photo heterogeneity) and gets the d50 shift only. Coarse soils = v5."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "research/me"); sys.path.insert(0, "src")
from v6_variants import curve, implied
from common import emd_rows
v5 = pd.read_csv("submission_v5.csv")
B3 = {"BS6-3": .319, "BS10": .348, "BS12": .308, "2-2": .406, "2-3": .517, "9-4": .379, "18-3": .330}
O5 = {"BS6-3": .343, "BS10": .352, "BS12": .299, "2-2": .405, "2-3": .536, "9-4": .375, "18-3": .348}
v = v5.copy()
for i, r in v.iterrows():
    k = [k for k in B3 if k in r.sample_id]
    if not k: continue
    k = k[0]; x = r.values[1:].astype(float); d, s = implied(x)
    dn = np.sqrt(B3[k] * O5[k]); sn = s  # sigma unchanged (v5); narrow variant saved as research/me/v6_narrow.csv
    v.iloc[i, 1:] = curve(dn, sn, x)
    print(r.sample_id[:26].ljust(26), "d50 %.3f->%.3f sig %.3f->%.3f" % (d, dn, s, sn), "F.2 %.1f->%.1f F.63 %.1f->%.1f" % (x[4], v.iloc[i, 5], x[5], v.iloc[i, 6]))
v.to_csv("submission_v6.csv", index=False)
e = emd_rows(v5.iloc[:, 1:].values, v.iloc[:, 1:].values); print("EMD v6 vs v5 per row", np.round(e, 2), "mean", e.mean().round(3))
b3 = pd.read_csv("research/codex6/candidate_bayes3.csv"); e = emd_rows(b3.iloc[:, 1:].values, v.iloc[:, 1:].values); print("EMD v6 vs Bayes3", np.round(e, 2), "mean", e.mean().round(3))
