"""Stage 3: assemble the final submission (v15) from the stage-1 and stage-2 outputs.

Inputs:
  research/codex9/candidate_private_median.csv  stage 1 scenario model (this file was submitted as v11)
  research/opus7/sand_rows.csv                  stage 2 second sand set (7 sands)
  research/gravel/rows.csv                      stage 0 stone measurement; only the KK 2-2 row is used, and its values
                                                are a judgement (see README, "Disclosure")

Steps, in the order they were applied during the competition:
  1. sands = per-sieve mean of the two sand sets (rounded half up to 4 decimals)
  2. Lidl row = the hand-set 0/32 base-course curve below
  3. the six sands we believed private: median grain size x 0.985 (shift inside the sand band, ends fixed)
  4. Kleinkummerfeld 2-2: coarse end set from the stone measurement, finer sieves rescaled to the new F(2 mm)

The committed submission_v12/v13/v14 files are snapshots from the competition, not outputs of this script:
v12 = v11 with the stage-2 sand rows alone and Lidl F(0.2)/F(0.63) = 10/16; v13 = steps 1-2 (Lidl 9/14.5);
v14 = steps 1-3; v15 = steps 1-4.

Run from the repository root:  python build_v15.py [--out submission_rebuilt.csv]
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm

COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
PRIVATE_SANDS = ["HPC_Airbus BS10-4bis7", "HPC_Airbus BS12-5bis8", "HPC_Kleinkummerfeld 2-2",
                 "HPC_Kleinkummerfeld 2-3", "HPC_Kleinkummerfeld 9-4", "HPC_Kleinkummerfeld 18-3"]
LIDL_ID = "HPC_Testfeld Lidl WHV"
STONES_ID = "HPC_Kleinkummerfeld 2-2"

# Lidl car park: a crushed-rock road base. Hand-set curve, not a model output. Agents read the largest stones off the
# test photos and disagreed (fable7: intermediate axes 32-36 mm, so 0/32; fable6: 30-40 mm, so 0/45; fable8: about
# 37 x 43 mm). We chose 0/32 and placed the curve inside that product's grading band, using a Gemini text prior and the
# red-team correction of F(0.2), F(0.63) in research/fable8/redteam.md.
LIDL = [0.0, 0.2, 1.0, 5.5, 9.0, 14.5, 25.0, 38.5, 70.0, 100.0, 100.0]

D50_FACTOR = 0.985          # research/debate/defender.md: 1.5 % finer had the smallest worst-case loss (judgement)
L2, L63 = np.log10(0.2), np.log10(0.63)


def read(path):
    return pd.read_csv(path).set_index("sample_id")[COLS].astype(float)


def band_fit(row):
    """Log-normal (log10 mean, width) of the sand band between F(0.063) and F(2) through F(0.2) and F(0.63)."""
    a, b = row[3], row[6]
    z1, z2 = norm.ppf((row[4] - a) / (b - a)), norm.ppf((row[5] - a) / (b - a))
    w = (L63 - L2) / (z2 - z1)
    return L2 - z1 * w, w


def shift_d50(row, factor):
    """Move the sand band's median by `factor`, keeping its width and both ends."""
    mu, w = band_fit(row)
    out, a, b, dl = row.copy(), row[3], row[6], np.log10(factor)
    out[4] = a + (b - a) * norm.cdf((L2 - mu - dl) / w)
    out[5] = a + (b - a) * norm.cdf((L63 - mu - dl) / w)
    return out


def build():
    v11 = read("research/codex9/candidate_private_median.csv")
    sands2 = read("research/opus7/sand_rows.csv")
    stones = pd.read_csv("research/gravel/rows.csv").set_index("sample_id")

    sub = v11.copy()
    # v12/v13: average the two sand sets, set the Lidl row
    mean = (v11.loc[sands2.index].values + sands2.values) / 2
    sub.loc[sands2.index] = np.floor(mean * 1e4 + 0.5) / 1e4      # rounded half up, as in the submitted file
    sub.loc[LIDL_ID] = LIDL
    # v14: private sands 1.5 % finer
    for sid in PRIVATE_SANDS:
        sub.loc[sid] = shift_d50(sub.loc[sid].values, D50_FACTOR).round(4)
    # v15: measured stones in Kleinkummerfeld 2-2
    row, s = sub.loc[STONES_ID].values.copy(), stones.loc[STONES_ID]
    row[:6] = row[:6] * s.F2 / row[6]
    row[6:9] = [s.F2, s.F6_3, s.F20]
    sub.loc[STONES_ID] = np.round(row, 4)

    p = sub.values                                   # validity checks the competition enforces
    assert np.all((p >= 0) & (p <= 100)) and np.all(np.diff(p, axis=1) >= -1e-9) and np.all(p[:, -1] == 100)
    return sub


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission_rebuilt.csv")
    args = ap.parse_args()
    sub = build()
    sub.reset_index().to_csv(args.out, index=False)
    ref = read("submission_v15_local.csv")
    diff = float((sub - ref.loc[sub.index]).abs().max().max())
    print(f"wrote {args.out}; max difference from the submitted v15 file: {diff:.6f}")
