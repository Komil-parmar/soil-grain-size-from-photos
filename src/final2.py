"""Final pipeline v2: physics-corrected curves for the test soils, built on top of submission_sandfix.csv.

Sands (7 soils with ~no particles > 2 mm at 4 px/mm):
  d50 (sieve-equivalent) = median of three independent estimates
    O: per-photo area-weighted (Kellerhals-Bray) truncated-lognormal fit of native-res Cellpose grains, median over
       photos, x0.9 sieve factor (research/opus/a13_recommended.py)
    A: autocorrelation width of native photos, calibrated on zoomed-out + blurred train gravels (research/fable/acf_cal.py)
    B: same-camera downscale self-calibration anchored on the best-segmented sand (research/fable/peaks2.py)
  curve between the fines level and F(2) = lognormal in log10(d) with sigma SIG (train clean sand H616 -> 0.25;
  Cellpose fits 0.17-0.21, selection-narrowed; typical SE sand Cu 2-3 -> 0.2-0.3).
  fines: lab convention for clean sands (no hydrometer): 0 at 0.002, tiny at 0.0063/0.02 (all clean train soils are 0).
  gravel tail F(2), F(6.3), F(20): per-value median of the reviewers' candidates (clods are not gravel).
Muenster / Lidl: area-weighted coarse particle CDF (calibrated within ~4 pp at 20 mm on train) + reviewer medians;
  removes the non-physical flat 9.1 % plateau.
Audorfring: per-value median of current / Fable / Gemini (clod hedge).
"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, COLS, SIEVES, W, emd_rows

S = np.array(SIEVES)
D50 = {  # soil: (O, A, B) in mm
    "HPC_Airbus BS6-3": (0.316, 0.30, 0.29),
    "HPC_Airbus BS10-4bis7": (0.336, 0.30, 0.29),
    "HPC_Airbus BS12-5bis8": (0.308, 0.26, 0.24),
    "HPC_Kleinkummerfeld 2-2": (0.399, 0.36, 0.37),
    "HPC_Kleinkummerfeld 2-3": (0.490, 0.42, 0.52),
    "HPC_Kleinkummerfeld 9-4": (0.315, 0.35, 0.35),
    "HPC_Kleinkummerfeld 18-3": (0.339, 0.34, 0.34),
}
# reviewer gravel tails for sands: F(2), F(6.3), F(20)  [Opus, Fable, Gemini]
TAIL = {
    "HPC_Airbus BS6-3": [(98.7, 98.8, 98.8), (98.0, 99.2, 99.8), (99, 100, 100)],
    "HPC_Airbus BS10-4bis7": [(93.2, 94.5, 95.8), (96.0, 98.4, 99.6), (96, 98, 99.5)],
    "HPC_Airbus BS12-5bis8": [(89.9, 95.6, 96.2), (97.0, 98.8, 99.7), (94, 97, 99.5)],
    "HPC_Kleinkummerfeld 2-2": [(98.8, 98.9, 98.9), (98.0, 99.2, 99.8), (99, 100, 100)],
    "HPC_Kleinkummerfeld 2-3": [(98.0, 98.1, 98.1), (97.0, 98.8, 99.7), (97.5, 99.5, 100)],
    "HPC_Kleinkummerfeld 9-4": [(96.0, 96.4, 96.4), (95.0, 98.0, 99.5), (95, 98.5, 100)],
    "HPC_Kleinkummerfeld 18-3": [(97.7, 97.8, 97.8), (96.5, 98.6, 99.65), (98, 99.5, 100)],
}
SIG = 0.22
FINES = {"Airbus": 3.5, "Kleinkummerfeld": 2.0}
BELOW = np.array([0.0, 0.05, 0.3])          # F(0.002), F(0.0063), F(0.02) as fraction of F(0.063)

FIXED = {
    # area-weighted coarse particles: <20 mm 26.7 %, <63 mm 89 % (edge-truncated stones -> lower); reviewers 78-88
    "HPC_Muenster_BS6_9_0-10m": [0.2, 0.4, 0.8, 1.5, 2.5, 4.0, 6.0, 10.0, 24.0, 83.0, 100.0],
    # area-weighted <20 mm 68 % (train bias ~+2.5) ; reviewers 59-65
    "HPC_Testfeld Lidl WHV": [0.3, 0.6, 1.4, 3.2, 5.5, 9.0, 14.0, 23.0, 63.0, 100.0, 100.0],
    # median of current / Fable / Gemini per value
    "HPC_Audorfring": [4.6, 9.7, 21.0, 34.0, 45.0, 51.0, 60.0, 76.0, 92.0, 100.0, 100.0],
}

def sand_curve(d50, F2, F63, F20, fines, sig=SIG):
    core = norm.cdf((np.log10(S) - np.log10(d50)) / sig)
    F = np.empty(11)
    F[:3] = fines * BELOW
    F[3] = fines
    F[4:6] = fines + (F2 - fines) * core[4:6] / core[6]
    F[6], F[7], F[8], F[9], F[10] = F2, F63, F20, 100.0, 100.0
    return np.maximum.accumulate(np.clip(F, 0, 100))

def build(sig=SIG, d50_scale=1.0, fines_scale=1.0, d50_pick="median"):
    sub = pd.read_csv(f"{ROOT}/submission_sandfix.csv").set_index("sample_id")[COLS].astype(float)
    for s, est in D50.items():
        d = {"median": np.median, "O": lambda e: e[0], "A": lambda e: e[1], "B": lambda e: e[2]}[d50_pick](est) * d50_scale
        tail = np.median(np.array(TAIL[s]), axis=0)
        f = FINES["Airbus" if "Airbus" in s else "Kleinkummerfeld"] * fines_scale
        sub.loc[s] = sand_curve(d, *tail, f, sig)
    for s, v in FIXED.items():
        sub.loc[s] = v
    assert (np.diff(sub.values, axis=1) >= -1e-9).all() and (sub["200"] == 100).all()
    return sub

if __name__ == "__main__":
    pd.set_option("display.width", 250)
    base = build()
    print(base.round(1).to_string())
    ref = pd.read_csv(f"{ROOT}/submission_sandfix.csv").set_index("sample_id")[COLS]
    print("\nEMD(v2, sandfix) per soil:\n", pd.Series(emd_rows(ref.values, base.values), index=ref.index).round(1).to_string())
    print("\nSensitivity (mean EMD vs v2 over 7 sands):")
    sands = list(D50)
    for name, kw in [("sigma 0.18", dict(sig=0.18)), ("sigma 0.26", dict(sig=0.26)), ("d50 x0.85", dict(d50_scale=0.85)),
                     ("d50 x1.15", dict(d50_scale=1.15)), ("fines x2", dict(fines_scale=2)), ("d50 = O only", dict(d50_pick="O")),
                     ("d50 = A only", dict(d50_pick="A")), ("d50 = B only", dict(d50_pick="B"))]:
        v = build(**kw)
        print(f"  {name:14s} {emd_rows(base.loc[sands].values, v.loc[sands].values).mean():5.2f}")
    out = base.reset_index().round(4)
    out.to_csv(f"{ROOT}/submission_v2.csv", index=False)
    print("\nwrote submission_v2.csv (NOT submitted)")
