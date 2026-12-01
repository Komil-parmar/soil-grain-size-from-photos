# Soil grain size from photos: 5th place solution (private 8.63)

Code for our solution to the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos).
The writeup explains the method; this repository rebuilds the final submission.

**Result:** private 8.63023 (5th of 1,070 teams), public 15.68288. The final submission is
`submission_v15_local.csv`.

## Quick start: rebuild the final submission

```
pip install -r requirements.txt
# copy sample_submission.csv from the competition's Data page into this folder
python reproduce.py
```

This takes about 5 minutes on a laptop CPU. It re-runs stages 1 to 3 below, checks every intermediate file against
its saved copy, and writes `submission_rebuilt.csv`. That file is **byte-identical** (apart from line endings) to the
file we submitted. `python reproduce.py --full` also re-runs the stage-1 simulation from scratch (about 2 more
minutes); it reproduces the same numbers. Tested on Windows 11 with Python 3.14.

## How the submission is built

```
stage 0  measurements on the photos (GPU, hours)        cached outputs are committed
   |       sand grain sizes (Cellpose + SandSnap calibration), stones over the full tray, coarse soils
   v
stage 1  scenario model -> v11                          research/codex8, research/codex9
stage 2  second, separately built sand set              research/opus7
   v
stage 3  assemble v15                                   build_v15.py
```

| Stage | Code | Output | Re-run by `reproduce.py` |
|---|---|---|---|
| 0a. Early pipeline: scale fix, Cellpose segmentation, texture features, baseline and "sand fix" submissions | `src/` | `submission.csv`, `submission_sandfix.csv`, ... | no (needs the photos and a GPU) |
| 0b. Sand estimator: truncated area-weighted log-normal on about 30 native-resolution crops per photo | `research/me/hires_dense.py`, `research/me/dense_fit.py` | `research/me/dense_fit.csv` | no |
| 0c. Calibration on SandSnap (beach-sand photos with sieve results), CNN, final sand d50 and sorting | `research/opus5/s01_prep.py` ... `s17_final.py` | `research/opus5/test_sands.csv` | no |
| 0d. Coarse soils (Münster, Lidl, Audorfring) | `research/fable6/*.py` | `research/fable6/coarse_rows.csv` | no |
| 0e. Full-tray stone detector, stones vs clods | `research/gravel/seg.py`, `detect.py`, `analyze.py` | `research/gravel/area_frac*.csv`, `rows.csv` | no |
| 1. Scenario model: plausible curves per soil, weighted, per-sieve weighted median | `research/codex8/model.py`, `research/codex9/factor.py`, `decision.py` | `research/codex9/candidate_private_median.csv` (= v11) | yes |
| 2. Second sand set: posterior over d50 and sorting, including a model of how the lab reports sieves | `research/opus7/p04_final.py`, `p05_shared.py`, `p06_write.py` | `research/opus7/sand_rows.csv` | yes |
| 3. Final assembly: average the two sand sets, Lidl curve, sands 1.5 % finer, stones in KK 2-2 | `build_v15.py` | `submission_rebuilt.csv` (= v15) | yes |

`submission_v12_local.csv` to `submission_v14_local.csv` are the intermediate files of stage 3, kept for reference.

## Running stage 0

Stage 0 needs the competition photos (`Test_All_Photos/`, `Training-All_Photos_updated/`, `Training_labels_updated.csv`,
`ppm_updated.csv`) in the repository root, a CUDA GPU (we used an RTX 3070 laptop GPU) and the packages in the second
part of `requirements.txt`. The SandSnap calibration also needs the SandSnap data
([McFall et al. 2022, Zenodo 10.5281/zenodo.7063226](https://doi.org/10.5281/zenodo.7063226), CC BY 4.0) in
`ext/sandsnap/`. The scripts were run one by one during the competition; each one's docstring says what it reads and
writes. The competition data and SandSnap images are not included here.

## Disclosure: what is a model output and what is a judgement

We want this to be checkable, so here is what the code does not decide on its own.

- **Values set by judgement, not computed:**
  - The Lidl car-park curve (`LIDL` in `build_v15.py`). The largest stones are 32 to 36 mm, so we treated the soil as a
    standard 0/32 crushed-rock base course and placed the curve inside that product's grading band.
  - The stone correction for Kleinkummerfeld 2-2 (`research/gravel/rows.csv`: F(2 mm) = 96.5, F(6.3) = 99.4,
    F(20) = 99.9). The detector measured 1.07 % stone area; we corrected it for missed stones (judged by eye) and for
    area-to-mass conversion. The other five rows in that file repeat the previous values.
  - The 1.5 % finer shift of the private sands (`D50_FACTOR`), chosen from a simulation of expected and worst-case loss
    (`research/debate/sim_defender.py`).
  - The alternative scenario curves written into `research/codex8/model.py` and `research/codex9/refit.py`, and the
    tables `research/opus7/prior_final.csv` and `research/fable6/coarse_rows.csv`. These were assembled from the
    stage-0 measurements plus geotechnical priors; no saved script writes them.
- **Public leaderboard scores were used as evidence.** Stage 1 weights its scenarios by the public scores of our own
  earlier submissions (`research/brief_round6.md` and `research/codex9/refit.py`). Stage 2 uses the public-score
  difference between v8 and v9 as a constraint, and `research/fable7/rows.csv` (rows fitted to public scores) as a soft
  observation. We did not submit any file whose public rows were fitted to the public scores.
- **Not used:** GRAI2/GRAI3 (model, demo or published curves), external labels for the test soils, label probing.
- **External data:** SandSnap only (CC BY 4.0). Pretrained model: Cellpose `cpsam` (BSD-3-Clause).
- **Who wrote the code:** most scripts were written by AI coding agents (Claude, OpenAI Codex) working under our
  direction. The folder names (`codex9`, `opus7`, `fable6`, ...) record which agent run produced them, and the `.md`
  files next to the scripts are their reports.
- **Gaps:** the table `ext/sandsnap/matched_all.csv` (which SandSnap image goes with which sieve result) was built
  during the competition without a saved script. Stage-0 outputs are committed as caches, not regenerated by
  `reproduce.py`.

## Licence

Code: Apache License 2.0 (see `LICENSE`). Competition data is not included and remains under the competition's terms.
