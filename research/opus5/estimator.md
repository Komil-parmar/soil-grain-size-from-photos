# Sand d50 / sigma estimator, validated on ~86 sieved SandSnap samples (opus5)

Everything is in `research/opus5/`. Nothing in `src/`, `cache/` or any outside CSV was changed, and nothing was submitted.
SandSnap was used as data only, at scale `mm_px`. Cross-validation is always grouped by sample (one site + d50 pair).

## TL;DR

1. **O is unbiased on average, but it barely tells sands of 0.24–0.5 mm apart.**
   - Validation set: 70 samples where O works (at least 3 grains above 0.2 mm per crop), d50 0.24–0.70 mm.
   - On d50 0.28–0.55 the mean O/label is 0.998, with a per-sample scatter of ×1.21 (1 sd).
   - Its response is strongly compressed: log O rises with slope 0.35 against log d50, and the correlation is only 0.41.
     - True 0.23–0.28 mm reads ×1.42 too high.
     - True 0.28–0.42 mm reads ×1.04–1.10 too high.
     - True above 0.5 mm reads ×0.70.
   - Over the whole valid range, O's LOO rms (×1.28) is no better than always predicting the SandSnap mean (×1.28).
   - O is very reproducible within a sample: split-half reliability is 0.92. So its error is a sample-specific bias that
     more crops will not remove.
   - The earlier "×1.00 ±8 %" (opus2, 7 sites) was a statement about the *mean* bias. It still holds. The per-sand error
     is about ×1.2–1.3.
2. **Blur (coordinator's flag): a sharper, test-like regime makes O read about 6 % lower.**
   - Paired test on 24 samples (d50 0.28–0.37), same crops: blur fixed at 0.45 px vs the per-tile hf match
     (median 0.65 px) gives O_f45/O_hf = 0.934.
   - On the same samples, O/label is 1.048 under hf and 0.978 under 0.45 px.
   - Fable's sharpest-third subset agrees: O/label 0.935 ± 0.038.
   - O's error does **not** depend on Fable's test-likeness distance: Spearman ρ = +0.16 (p = 0.27) on d50 0.28–0.55,
     n = 51. The most test-like third reads 0.983.
   - I use O_tc = O × 1.035 (bracket 1.00–1.07).
3. **Learned estimators beat O on SandSnap.** The best is a small CNN trained with sharpness augmentation, combined with
   Cellpose-feature models.
   - Grouped-LOO rms in log10 (×-factor) on the 70 valid samples:

     | estimator | all valid | test-like third | d50 0.25–0.45 |
     |---|---|---|---|
     | O_tc | 0.106 (×1.28) | 0.118 (×1.31) | 0.097 |
     | constant (SandSnap mean) | 0.108 | 0.092 | 0.070 |
     | Cellpose-feature models: median(O_tc, cellpose/rf, cp_small/rf, cp_small/gbm) = **E** | 0.092 | 0.079 | 0.064 |
     | CNN (tag c) | **0.076** (×1.19) | 0.076 | 0.066 |
     | **geomean(CNN, E) — chosen** | 0.079 | **0.072** (×1.18) | **0.059** |

   - On all 86 samples, including the fine ones where O fails, the CNN gets 0.083 with correlation 0.82.
   - Texture regressions (ACF, PSD, LoG, granulometry) reach 0.085 on SandSnap but read the test sands 10–40 % finer. They
     are excluded, as Fable predicted.
   - The CNN does **not** show that artefact. Training with unsharp-mask and blur augmentation made it insensitive to
     sharpness: adding 0.25 or 0.5 px of blur to the test photos changes its predictions by 0 and +2–3 %. Its test
     predictions agree with O to within about 10 %, except BS12.
   - The CNN's and O's SandSnap residuals correlate at 0.77. They share a sample-specific error, so combining them helps
     only modestly.
4. **Sigma cannot be calibrated from the photos with SandSnap.**
   - O's spread s barely responds to the sieve sigma: s ≈ 0.11 + 0.20·sigma, correlation 0.33.
   - No learned model beats a constant by more than 10 % (rms 0.043–0.048 vs 0.050). The CNN's sigma head predicts the
     beach prior, about 0.15.
   - The opus2 rule "s + 0.048" does not hold on the larger set: the mean of sieve sigma − s is +0.006. It is about
     +0.05 only for broad samples (sigma ≥ 0.17), and about −0.03 for well-sorted ones.
   - Recommendation: sigma = max(0.20, s + 0.03), where 0.20 is a glacial/fluvial prior rather than a SandSnap result.
     80 % interval ±0.064.

## Final per-sand values (`test_sands.csv`; details in `test_sands_detail.csv`)

| sand | **d50** | 80 % | **sigma** | 80 % | O (raw) | CNN | E (Cellpose models) | v5 approx d50 / sigma |
|---|---|---|---|---|---|---|---|---|
| Airbus BS10-4bis7 | **0.352** | 0.280–0.444 | **0.200** | 0.136–0.264 | 0.349 | 0.356 | 0.349 | 0.33 / 0.22 |
| Airbus BS12-5bis8 | **0.299** | 0.237–0.377 | **0.200** | 0.136–0.264 | 0.315 | 0.279 | 0.320 | 0.27 / 0.23 |
| Airbus BS6-3 | **0.343** | 0.272–0.433 | **0.268** | 0.204–0.332 | 0.323 | 0.330 | 0.357 | 0.30 / 0.28 |
| Kleinkummerfeld 18-3 | **0.348** | 0.275–0.441 | **0.234** | 0.169–0.298 | 0.331 | 0.314 | 0.387 | 0.32 / 0.26 |
| Kleinkummerfeld 2-2 | **0.405** | 0.304–0.539 | **0.202** | 0.138–0.266 | 0.406 | 0.390 | 0.420* | 0.39 / 0.23 |
| Kleinkummerfeld 2-3 | **0.536** | 0.403–0.713 | **0.200** | 0.136–0.264 | 0.508 | 0.547 | 0.526* | 0.49 / 0.23 |
| Kleinkummerfeld 9-4 | **0.375** | 0.296–0.476 | **0.211** | 0.147–0.275 | 0.381 | 0.353 | 0.398 | 0.37 / 0.26 |

Notes on the table:
- \* KK 2-2 and KK 2-3 have Cellpose coverage and density above the SandSnap p95, so the feature models would
  extrapolate. For these two, E is replaced by O_tc. The feature models alone gave 0.48–0.56 for KK 2-2.
- The "v5 approx" column is a rough probit read of the v5 rows, given for orientation only.
- How the 80 % intervals were built: the log-sd combines four terms in quadrature.
  - The test-like-third LOO rms: 0.072 for the chosen estimator, 0.092 for the two KK sands that fall back to O_tc.
  - A blur term.
  - A 0.03 domain term (beach/dune vs glacial/fluvial sand).
  - Photo-to-photo spread.
- Because of the compression, the intervals are not symmetric in reality: a truly 0.25 mm sand reads about 0.30–0.34.
  BS12 is therefore the most likely to be finer than stated.
- Relative to v5, the estimates are 0–10 % coarser for BS6-3, KK 18-3 and BS12, and about equal elsewhere. All v5
  values lie inside the 80 % intervals.

## What was run

| step | script | output |
|---|---|---|
| Tiles → test regime (LANCZOS to 19.525 px/mm, blur hf-matched / 0.75 / 0.45 px, JPEG q92); 1,362 tiles, 86 samples | `s01_prep.py`, `s01b_f45.py` | `tiles.parquet`, `deg/` |
| O segmentation (117 px crops → 600 px BICUBIC → cpsam), 8–12 crops per sample; 10 opus2 sites reused (same settings) | `s02_seg.py` | `seg_hf/`, `seg_f45/` |
| O validation by d50 bin, sigma | `s04_O.py` | `O_samples_hf.csv` |
| Blur pairing hf vs 0.45 px | `s08_blur.py` | `blur_paired.csv` |
| Floor and weighting variants (higher floors are unstable; no gain) | `s10_floor.py` | `floor_variants_hf.csv` |
| Split-half reliability | `s11_split.py` | |
| Calibration curves (identity, forward, inverse) | `s12_cal.py` | `test_calibrations.csv` |
| Texture features | `s03_tex.py` | `tex_ss.parquet`, `tex_test.parquet` |
| Learned per-sample models (ridge, PLS, GBM, RF × feature sets) | `s07_learn.py`, `s13_apply.py` | `learn_results*.csv`, `test_estimates_all.csv`, `loo_predictions.csv` |
| CNN (grey 128 px patches, labels in px, scale augmentation f = 0.7–1.4, sharpness augmentation, 5 grouped folds × 20 epochs) | `s05_cnnprep.py`, `s06_cnn.py`, `s14_cnn_eval.py` | `cnn_oof_c.csv`, `cnn_test_c.csv`, `cnn/c_fold*.pt` |
| CNN sharpness diagnostic | `s15_cnn_blurdiag.py` | `cnn_blurdiag_c.csv` |
| Sigma models | `s16_sigma.py` | |
| Final values | `s17_final.py` | `test_sands.csv`, `test_sands_detail.csv` |
| Fable's `f7_join_O.py` re-run on 73 samples | `research/fable5/` | `ss_O_joined.csv` |

## Caveats

- **The GPU was shared** with other agents' jobs and was thermally throttled (SM clock down to 210 MHz).
  - Later samples got 8 crops instead of 12.
  - The 0.45 px variant covers 25 samples (0.28–0.37 mm) only.
  - No second Cellpose pass was run.
- **Domain.** SandSnap is sunlit beach and dune quartz; the test sands are diffusely lit, grey and opaque.
  - No label from the test domain exists. The 0.03 domain term is a judgement, not a measurement.
  - The CNN agreeing with O on the test sands, two methods with very different failure modes, is the main reassurance.
- **Label quirks.** A few tiles-set labels have impossible percentiles (d84 < d16). Their sigma was masked; their d50
  was kept.
- **Test-like subset.** "Test-like" means Fable's appearance distance. No SandSnap sample lies inside the test cluster,
  so the test-like rms values are still extrapolations.
