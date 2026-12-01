"""Final per-sand d50 / sigma with 80 % intervals -> test_sands.csv.
d50 estimator 'E': median of {O_tc, cellpose/rf, cp_small/rf, cp_small/gbm} (Cellpose-feature models only; texture and
CNN excluded as out-of-distribution on the test photos).  O_tc = O x 1.035 (test-regime blur: hf-match vs r99-match
bracket 1.00-1.07).  Sands whose Cellpose coverage/density lies above the SandSnap p95 (KK 2-2, KK 2-3) fall back to O_tc.
log-sd = sqrt(model^2 + blur^2 + domain^2 + photo^2); model = LOO rms on the test-like SandSnap third."""
import numpy as np, pandas as pd
from scipy.stats import norm
from common5 import *
Z = 1.2816
E = pd.read_csv(f"{O5}/test_estimates_all.csv").set_index("est")
st = pd.read_pickle(f"{O5}/final_state.pkl"); Tt = st["Tt"].set_index("soil")
L = pd.read_csv(f"{O5}/loo_predictions.csv", index_col=0)
FAC = 1.035; BLUR = np.log10(1.07) / 2 / 1.0   # half-range of the 1.00-1.07 bracket as 1 sd
DOMAIN = 0.03                                    # beach/dune -> glacial/fluvial, not measurable here
mem = ["cellpose/rf", "cp_small/rf", "cp_small/gbm"]
ens = pd.concat([L.O + np.log10(FAC) - np.log10(1.0), L[mem]], axis=1).median(1)
tl = L.testlike.values
rms_ens = np.sqrt(np.mean((ens - L.y)[tl] ** 2)); rms_O = np.sqrt(np.mean(((L.O + np.log10(FAC)) - L.y)[tl] ** 2))
print(f"LOO rms on test-like third: ensemble {rms_ens:.4f}, O_tc {rms_O:.4f}; all valid: ensemble {np.sqrt(np.mean((ens-L.y)**2)):.4f}, O_tc {np.sqrt(np.mean(((L.O+np.log10(FAC))-L.y)**2)):.4f}")
OOD = {"Kleinkummerfeld 2-2", "Kleinkummerfeld 2-3"}
# CNN (s06 tag c, 5 grouped folds, sharpness-augmented): fold-median of per-photo predictions, median over photos
C = pd.read_csv(f"{O5}/cnn_test_c.csv"); C["d"] = 10 ** C.ld50px / 19.525
cnn = C.groupby(["sample_id", "img"]).d.median().groupby("sample_id").median(); cnn.index = cnn.index.str[4:]
cnn_ph = C.groupby(["sample_id", "img"]).d.median().groupby("sample_id").apply(lambda v: np.log10(v).std() / np.sqrt(len(v))); cnn_ph.index = cnn_ph.index.str[4:]
LC = pd.read_csv(f"{O5}/loo_predictions_withcnn.csv", index_col=0); tlc = LC.testlike.values
rms_cE = np.sqrt(np.mean((LC["cnn+E"] - LC.y)[tlc] ** 2)); rms_cO = np.sqrt(np.mean((LC["cnn+O"] - LC.y)[tlc] ** 2))
print(f"LOO rms on test-like third: CNN+E {rms_cE:.4f}, CNN+O_tc {rms_cO:.4f}")
v5 = pd.read_csv(f"{R}/submission_v5.csv").drop_duplicates("sample_id").set_index("sample_id")
def v5_d50(sid):
    r = v5.loc["HPC_" + sid]; f1, f2 = r["0.2"] / 100, r["0.63"] / 100; z1, z2 = norm.ppf(f1), norm.ppf(f2)
    sl = (z2 - z1) / (np.log10(0.63) - np.log10(0.2)); return 10 ** (np.log10(0.2) + (0 - z1) / sl), 1 / sl
rows = []
for soil in Tt.index:
    O_tc = Tt.loc[soil, "O"] * FAC
    vals = [O_tc] + [E.loc[m, soil] for m in mem]
    if soil in OOD: e, mrms, meth = O_tc, rms_cO, "geomean(CNN, O_tc); Cellpose-feature models skipped (coverage above SandSnap p95)"
    else: e, mrms, meth = float(np.median(vals)), rms_cE, "geomean(CNN, median(O_tc, cellpose/rf, cp_small/rf, cp_small/gbm))"
    d = float(np.sqrt(e * cnn[soil]))
    sd = np.sqrt(mrms ** 2 + (BLUR / 2) ** 2 + DOMAIN ** 2 + (Tt.loc[soil, "meas"] ** 2 + cnn_ph[soil] ** 2) / 4)
    s = Tt.loc[soil, "s"]; sig = max(0.20, s + 0.03); ssd = 0.05
    vd, vs = v5_d50(soil)
    rows.append(dict(soil=soil, d50=round(d, 3), d50_lo=round(d / 10 ** (Z * sd), 3), d50_hi=round(d * 10 ** (Z * sd), 3),
                     sigma=round(sig, 3), sigma_lo=round(max(0.12, sig - Z * ssd), 3), sigma_hi=round(sig + Z * ssd, 3), method=meth,
                     O=round(Tt.loc[soil, "O"], 3), CNN=round(cnn[soil], 3), E=round(e, 3), members=" / ".join(f"{v:.3f}" for v in vals), s_O=round(s, 3), logsd=round(sd, 3),
                     v5_d50_approx=round(vd, 3), v5_sigma_approx=round(vs, 3)))
F = pd.DataFrame(rows); pd.set_option("display.width", 300); print(F.to_string(index=False))
F[["soil", "d50", "d50_lo", "d50_hi", "sigma", "sigma_lo", "sigma_hi", "method"]].to_csv(f"{O5}/test_sands.csv", index=False)
F.to_csv(f"{O5}/test_sands_detail.csv", index=False)
