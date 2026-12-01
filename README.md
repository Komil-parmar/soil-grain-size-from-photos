# Soil grain size from photos: 5th place solution (private 8.63)

Code for our solution to the Kaggle competition
[Predicting Soil Grain Size Distributions from Images](https://www.kaggle.com/competitions/soil-grain-size-from-photos).
The writeup on Kaggle explains the method. This repository rebuilds the final submission, and the
[Disclosure](#disclosure) section lists every input that was not computed by code.

**Result:** private 8.63023 (5th of 1,070 teams), public 15.68288. The final submission is
`submission_v15_local.csv`; our second selected final was `submission_v9_coarser_sand.csv` (private 12.45).

## Quick start: rebuild the final submission

```
pip install -r requirements.txt
# copy sample_submission.csv from the competition's Data page into this folder
python reproduce.py
```

This takes 5 to 6 minutes on a laptop CPU. It re-runs stages 1 to 3 below, checks every intermediate file against its
saved copy, and writes `submission_rebuilt.csv`. That file is byte-identical to the file we submitted, apart from line
endings. `python reproduce.py --full` also re-runs the stage-1 simulation from scratch (about 2 more minutes) and gives
the same numbers; it rewrites `research/codex9/factored.npz`, which git then shows as modified because the archive
stores time stamps. Tested on Windows 11 with Python 3.14 only; we have not tested Linux.

## How the submission is built

```
stage 0  measurements on the photos (GPU, hours)        outputs committed as caches; partly not re-runnable (see Gaps)
   |       sand grain sizes (Cellpose + SandSnap calibration), stones, coarse soils, plus readings by eye (Disclosure)
   v
stage 1  scenario model -> v11                          research/codex8, research/codex9
stage 2  second sand set                                research/opus7
   v
stage 3  assemble v15                                   build_v15.py
```

| Stage | Code | Output | Re-run by `reproduce.py` |
|---|---|---|---|
| 0a. Early pipeline: scale fix, Cellpose segmentation, texture features, first submissions | `src/prep.py`, `feat_*.py`, `final.py`, `final2.py`, `final3.py` | `submission.csv` (baseline); v2/v3 drafts | no |
| 0b. Sand estimator O: truncated area-weighted log-normal on about 30 native-resolution crops per photo | `research/me/hires_dense.py`, `dense_fit.py` | `research/me/dense_fit.csv` | no |
| 0c. SandSnap calibration, CNN and Cellpose-feature models, final sand d50 and sorting | `research/opus5/s01_prep.py` ... `s17_final.py` | `research/opus5/test_sands.csv` | no |
| 0d. Coarse-soil analysis (Münster, Lidl, Audorfring) | `research/fable6/*.py` (analyses and images only) | report `research/fable6/coarse.md`; the table `coarse_rows.csv` was written by hand from it | no |
| 0e. Full-tray stone detector, stones vs clods | `research/gravel/seg.py`, `detect.py` (first try), `analyze.py` | `research/gravel/area_frac*.csv`; `rows.csv` written by hand from them | no |
| 1. Scenario model: plausible curves per soil, weighted (partly by public scores), per-sieve weighted median | `research/codex8/model.py`, `research/codex9/factor.py`, `decision.py` (`refit.py` is a library) | `research/codex9/candidate_private_median.csv` (= v11) | yes |
| 2. Second sand set: the stage-0 sizes plus a model of how labs report sieves, a shared sorting term and public-score constraints | `research/opus7/p04_final.py`, `p05_shared.py`, `p06_write.py` | `research/opus7/sand_rows.csv` | yes |
| 3. Final assembly | `build_v15.py` | `submission_rebuilt.csv` (= v15) | yes |

Other committed submissions: `submission_alt_plsheavy.csv` (a PLS-heavy variant of the baseline, public 62.18),
`submission_sandfix.csv` (sand grains measured in the test photos, public 39.71), `submission_sandblend.csv` (50/50 of
those two), `submission_v7.csv`, and v8 to v10 (built by `research/codex8`). Stage 1 needs them because it conditions on
their public scores. `submission_v12/v13/v14_local.csv` are snapshots of stage 3 from the competition; the docstring of
`build_v15.py` says what each contains. The `research/codex8/candidate_*.csv` files that were never submitted are kept
because `research/codex8/decision.py` reads them.

## Disclosure

We want this to be checkable, so here is everything the code does not decide on its own. A human (the team) approved
every value that was submitted.

### 1. Values read off the test photos by eye (by AI agents or by us)

Rule 3.4.b of the competition forbids "hand labeling or human prediction" of test records. Several inputs below came from
looking at the test photos rather than from code. We consider them closer to expert feature engineering (reading stone
sizes, telling clods from stones) than to labelling, but it is a judgement call, so we list them:

- **Münster and Audorfring:** stone dimensions, stone masses and the 63 mm retention call were read off the photos by an
  agent (`research/fable6/coarse.md`, e.g. a block of about 103 × 80 mm, P ≈ 0.8 retained). They went into
  `research/fable6/coarse_rows.csv`, which stage 1 uses as scenario curves. v15's Audorfring and Münster rows are v11's.
- **Coarse-soil scenario curves in `research/codex8/model.py`** (constants `AUD`, `MUN`, `LIDL`): written by Claude agents
  from the photos (labelled "Opus 3", "Opus 4"), by Gemini from a text description of the photos (labelled "Gemini 3"),
  or as unaided readings (labelled "blind"; see `research/blind/blind_coarse.md`).
- **Sand sizes in earlier rounds:** `D3` and `D3_SIGMA` in `research/codex8/model.py` are the round-3 sand centres from
  `research/codex3/decision.md`. They combine estimator O with a visual match of test crops to labelled SandSnap tiles
  at the same scale (`research/fable2/redteam.md`), with visual weights of 0.23 to 0.48. Stage 1 gives `D3` half of its
  size-model weight.
- **Lidl car park:** the whole row (`LIDL` in `build_v15.py`) is hand-set. Its identification as a 0/32 crushed-rock base
  course rests on stone sizes read from the photos, and the agents disagreed (32–36 mm and 0/32 in `research/fable7`;
  30–40 mm and 0/45 in `research/fable6/coarse.md`; about 37 × 43 mm in `research/fable8/redteam.md`). We chose 0/32.
- **Kleinkummerfeld 2-2 stones:** the detector measured 1.07 % stone area. The recall correction (2–4×) was judged by eye,
  and the area-to-mass factor is geometric, giving the hand-written F(2 mm) = 96.5, F(6.3) = 99.4, F(20) = 99.9 in
  `research/gravel/rows.csv`. The other rows in that file are not used.
- **Red-team checks** (`research/fable8/redteam.md`) included hand counts of pebbles and visual grain-size estimates on
  test photos; they changed the Lidl F(0.2) and F(0.63).

### 2. Other hard-coded values for the test soils

- `research/codex8/model.py`: `SAND_FINES` and `SAND_TAIL` (fines and gravel tail per sand, from the clean-sand lab
  convention and the clod analysis), `peer[2] = .280` (a manual override of BS12's size), and the KK 9-4 per-photo
  factors `[.293, .381, .476]`.
- `research/codex9/refit.py`: the expanded alternative curves for Audorfring, Münster and Lidl.
- `research/opus7/prior_final.csv` (hand-written): d50 = `research/opus5/test_sands.csv` × 1.012 (a sharpness
  transfer); sorting prior ½(s + 0.03) + ½ · 0.19, where s is estimator O's spread and 0.19 a regional prior
  (`research/opus7/sands.md`); log-sd 0.088 (0.104 for KK 2-2 and KK 2-3).
- `research/opus7/p04_final.py`: `S_O` and `HET` (extra spread for the photo-to-photo variation of KK 9-4).
- `research/opus7/p01_post.py` `WORLDS` and `p05_shared.py` `W90`: probabilities of which soils are public, typed in
  from stage 1 (`W90` puts BS6-3 as the only public sand at 0.90).
- `build_v15.py`: `D50_FACTOR = 0.985`, chosen with the simulation in `research/debate/sim_defender.py`.
- The last two edits (`D50_FACTOR` and the KK 2-2 stones) were applied only to soils we believed private, so they could
  not change the public score.

### 3. Public leaderboard scores were used as evidence

We used the public scores of our own submissions in three ways:

1. **To infer which 3 soils are public.** Stage 1 gave BS6-3, Audorfring and Münster 50.8 % before v11's score
   (`research/codex9/refit.md`); stage 2 later assumed 0.9. The hosts never confirmed it. Some submissions (v8 to v10)
   were chosen partly for what their public score would tell us about the split.
2. **Stage 1 conditions all ten rows on those scores.** So v11's, and hence v15's, Audorfring and Münster rows are
   posterior medians that are partly fitted to the public scores.
3. **Stage 2** uses the v8 − v9 public-score difference as a constraint on the public sand, and a nine-score fit of
   BS6-3's F(0.2) (25.3 ± 3, from `research/fable7/rows.csv`) as a soft observation. Through the shared sorting term this
   also moves the private sands.

We did not submit the "lbfit" builds, whose three public rows were fitted directly to the scores. We never probed
individual labels with constructed submissions.

### 4. Data, models and authorship

- **Not used:** GRAI2/GRAI3 (model, demo or published curves), external labels for the test soils, probing of
  individual labels.
- **External data:** SandSnap, McFall, Buscombe, Whitmeyer, Young and Stever (2022), "The SandSnap Project: 2020–2021
  sieved grain-size data and associated sediment imagery", Zenodo,
  [10.5281/zenodo.7063226](https://doi.org/10.5281/zenodo.7063226), CC BY 4.0.
- **Pretrained model:** Cellpose (BSD-3-Clause) with its `cpsam` weights, which build on Meta's Segment Anything
  (Apache-2.0).
- **Who wrote the code:** AI coding agents working under our direction wrote almost all of it: the Claude Code session
  that coordinated the work (`src/`, `research/me/`, `build_v15.py`, `reproduce.py`), Claude subagents (folders
  `opus*`, `fable*`, `blind`, `debate`, `gravel`) and OpenAI Codex (`codex*`). Gemini, given text descriptions of the photos but never the photos, proposed geotechnical priors
  and some full candidate curves for the coarse soils. The `.md` files next to the scripts are the agents' original
  reports, kept verbatim: instructions in them were for us during the competition, and some files they link to are not
  included.

### 5. Gaps: what cannot be regenerated from this repository

Stages 1 to 3 are fully reproducible from the committed caches. Stage 0 is not, even with the photos and a GPU:

- the SandSnap matching table `ext/sandsnap/matched_all.csv` and the opus2 SandSnap segmentation and blur statistics
  that `research/opus5/s01_prep.py`, `s03_tex.py` and `s04_O.py` import (`research/opus2/`, not included);
- fable5's appearance features read by `research/opus5/s07_learn.py`;
- the round-1 to round-3 research behind `src/final2.py` and `src/final3.py` and behind `D3`, and the scripts that wrote
  the sand fix, PLS-heavy, blend and v7 submissions;
- the CNN weights (`research/opus5/cnn/`) and opus5's intermediate files;
- `research/codex12/candidate_skeptic.csv`, which `research/debate/sim_defender.py` reads; the simulation's report
  (`defender.md`) also covers scenarios that the committed script does not define;
- the hand-written tables `research/fable6/coarse_rows.csv`, `research/gravel/rows.csv` and
  `research/opus7/prior_final.csv` (no script writes them; their sources are listed above);
- `research/codex9/geometry.json` (written by `research/codex9/geometry.py`, a diagnostic not needed for v11).

## Running stage 0

Stage 0 needs the competition files in the repository root: `Test_All_Photos/Test_All_Photos/`,
`Training-All_Photos_updated/Training-All_Photos_updated/` (nested, as unzipped from Kaggle),
`Training_labels_updated.csv` and `ppm_updated.csv`. It also needs SandSnap in `ext/sandsnap/` and a CUDA GPU (we used an
RTX 3070 laptop GPU). Install the stage-0 packages listed in `requirements.txt`; for a CUDA build of torch on Windows use
`pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126`.

Run the scripts from the repository root. Paths are relative to the environment variable `SOIL_ROOT` (default `.`).
The order we used, with rough GPU times:

1. `src/prep.py`, then `src/feat_tex.py`, `src/feat_seg.py` and `src/feat_hires.py` (about 40 minutes); they write
   `cache/`.
2. `research/me/hires_dense.py`, then `research/me/dense_fit.py` (about 1 hour).
3. `research/opus5/s01_prep.py` to `s17_final.py` in order (several hours; needs the missing opus2 and fable5 inputs).
4. `research/gravel/seg.py`, then `research/gravel/analyze.py` (about 1 hour).

Each script's docstring says what it reads and writes. The competition data and SandSnap images are not included here.

## Licence

Code: Apache License 2.0 (see `LICENSE`), copyright 2026 Komil Parmar. Competition data is not included and remains under
the competition's terms.
