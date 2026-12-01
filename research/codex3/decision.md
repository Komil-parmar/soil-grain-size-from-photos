# Soil grain-size decision

29 November 2026 · CPU-only analysis

The predictive median in [candidate_bayes.csv](candidate_bayes.csv) has **13.75 expected EMD**, compared with **13.94 for v3**, **17.07 for v2** and **26.93 for sandfix**. These are model-conditional risks over the ten soils. The expected advantage over v3 is **0.19 EMD**, with a central 80% interval of **−0.53 to +0.89** for the realized advantage under this model. The candidate is a research artifact. No submission was made.

The sand decisions at **0.2 and 0.63 mm** account for about **76% of modeled risk on the seven sands**. BS12 and KK 9-4 at 0.2 mm and KK 2-3 at 0.63 mm have the largest individual expected losses. Audorfring has the largest total uncertainty, especially across 0.063–2 mm. Independent sand-size calibration ranks first for more evidence. Measuring how much of Audorfring would disperse into the matrix ranks second.

## Objective and checks

For cumulative passing percentage \(Y_{ij}\), soil \(i\) and sieve \(s_j\), loss is \(\sum_{j=1}^{10} w_j |Y_{ij}-a_{ij}|\), with \(w_j=\log_{10}(s_{j+1}/s_j)\). Each weight is positive and the weights sum to 5. At each sieve, the expected absolute loss is minimized by a marginal median. The draws are monotone, so the median at each smaller sieve is at most the median at the next sieve. The coordinatewise solution is therefore feasible without an isotonic adjustment. F(200) is fixed at 100. [Brief](../brief.md) · [Metric implementation](../../src/common.py)

I drew 90,000 joint sets of ten curves to compute the candidate and used a separate 90,000 draws from the same model to compute its risk alongside the three saved CSVs. Each draw gives a complete monotone curve for each soil. Shared sand calibration and reporting uncertainties persist across soils within a draw. The score is an equal-soil average. An equally likely unknown seven-soil subset has the same expected average. The reported subset bounds also cover every possible seven-soil subset without using public scores to infer membership. The three files were aligned by sample ID. The saved v3 has **0/0/0** for Münster at 0.002/0.0063/0.02 mm, although the Round 2 outcome lists **0.3/0.5/1.0**. The saved v3 also has zeros at those sieves for all seven sands. [Round 2 outcome](../brief_round2.md#round-2-outcome--v3-srcfinal3py--submission_v3csv-not-submitted) · [v3](../../submission_v3.csv) · [v2](../../submission_v2.csv) · [sandfix](../../submission_sandfix.csv)

The observed evidence calibrates parts of the model. Error-transfer multipliers, visual reliability, material-regime probabilities, and the finer-than-resolution priors are judgment calls. The 80% sieve intervals and score intervals express predictive uncertainty under those choices. The paired Monte Carlo standard errors only quantify integration noise. The official Kaggle pages returned titles without readable text in the web reader. I used the local briefs and metric code for the contract and kept the synthesis free of leaderboard-derived inputs, published test grades, and GRAI2/GRAI3. [Project restrictions](../brief.md) · [Kaggle rules](https://www.kaggle.com/competitions/soil-grain-size-from-photos/rules) · [Kaggle evaluation](https://www.kaggle.com/competitions/soil-grain-size-from-photos/overview/frequently-asked-questions)

## Predictive model and evidence weights

### Sands

- **Size.** O is the area-weighted, left-truncated Cellpose fit aggregated by photo median and multiplied by 0.9. Its geometric-mean O/label ratio is 1.00 on the seven usable SandSnap sites, with log-site SD \(\ln(1.23)\). I use that scatter per soil and a shared \(\ln(1.11)\) SD, combining the uncertainty in mean calibration and blur transfer. I inflate the O site SD by 40% for BS12, where detection approaches the cutoff, and 75% for KK 9-4, where the photos vary substantially. BS6-3 and KK 18-3 get 10% and 12% inflations for weaker/stressed views. The other three use the baseline. Tile counts establish detection support. Repeated tiles and photos add no independent calibration sites. [Opus 2 calibration](../opus2/calibration.md) · [Codex 2 replay](../codex2/audit.md)
- **Visual size check.** I center the Fable 2 size reading at the geometric midpoint of each corrected SandSnap range. I use a deliberately broad visual log-site SD of 0.32, or 0.38 for KK 9-4, and shared SD 0.08. The estimated correlations with O are 0.40 within a soil and 0.50 for shared shifts. If \(V_O,V_V\) are total error variances and \(C\) their covariance, the visual weight is \((V_O-C)/(V_O+V_V-2C)\), clipped to 0–0.50. The resulting visual weights are 0.23–0.48. The visual reading shares imagery and reference domains with O, even though it was elicited by a different method. A, B, and the failed Fable 2 texture calibrations carry zero base weight. S1 appears as a correlated fine-size transfer scenario in the sensitivity table. [Corrected same-scale comparison](../fable2/redteam.md#correction-mm_px-scale) · [ACF transfer assessment](../opus2/calibration.md)
- **Sorting and curve assembly.** The shift of +0.048 in log10 width has site-held-out RMS 0.031 on SandSnap. I use the corrected widths, add 0.022 log10 transfer uncertainty and shrink toward 0.22 with a 0.055 prior SD. This places about 68% weight on the corrected width. Each draw has fines F(0.063), a log-normal sand component supported on 0.063–2 mm, and a positive gravel tail. The conditional sand CDF subtracts the lower endpoint and normalizes between both anchors. Its location is solved so the full, bulk curve reaches 50% at the sampled sieve-equivalent d50. H616 and the conditional shape exercise support retaining a log-normal central family. [Sorting calibration](../opus2/calibration.md#4-sorting-sigma) · [Shape and normalization audit](../codex2/audit.md)
- **Fines and gravel.** The lognormal F(0.063) priors have medians 3.5/3.5/4.0 pp for BS6-3/BS10/BS12, 1.8 for KK 2-2 and 2-3, and 2.15 for KK 9-4 and 18-3, with log-SDs 0.47–0.55 plus a shared 0.14. The choices use the clean-grain regime and Fable 3 ranges. Pellets and finger marks alone give weak fines evidence. Four of six train soils at or below 5% fines have three sub-0.063 zeros. I represent the possible reporting convention with a zero atom, whose probability falls from about 0.85 to 0.15 as fines increase through 5.1 pp. Otherwise the three sub-sieve ratios move together. For the gravel band I sample one of the Opus 1b, Fable 1 and Gemini 1 tails with weights 20/50/30 and perturb the retained masses jointly. This keeps correlated clod and coverage guesses from acting like three precise readings. F(63) is 100 in the sand draws. [Round 1 synthesis](../experiments.md) · [Fines controls and ranges](../fable3/fines_blindspots.md) · [Train audit](../codex2/audit.md)

### Audorfring

I assign **85% probability to a clod-rich till regime**. The Fable 2 and Fable 3 rows share the Fable review lineage and views and receive 25% each conditional on till. The blind row receives 50%. The remaining 15% uses the sandfix stone-rich reading and the Fable 1 mixed-clod hedge in 60/40 proportions. A shared cohesion perturbation shifts fines and parts of the sand band together, and a separate gravel perturbation moves F(2) and the retained tail. The visual 80% limits on fines and gravel anchor the scale of the perturbations. The observed clods, similar matrix and limited clean clasts make the till regime plausible. They only weakly quantify mass through the fine and intermediate sieves. The range includes the possibility that some apparent aggregates are durable grains. Raw dry-lump segmentation provides a useful stone-rich scenario and has no calibrated mass interpretation within the till regime. [Fable 2](../fable2/redteam.md#3-per-soil-verdicts) · [Blind reading](../blind/blind_coarse.md#1-audorfring-grey-glacial-till-geschiebemergel-type-dry-and-crumbly) · [Fable 3](../fable3/fines_blindspots.md#21-audorfring-coarse-end-is-a-hedge-not-a-best-estimate-about-10-emd)

### Münster and Lidl

- **20 mm.** The pooled area-weighted particle CDF has 3.80 pp train MAE and +2.744 pp signed bias. Bias-corrected centers are 24.00 and 65.54. The thin-layer conversion gives 23.69 and 62.78 and has 6.45 pp family-held-out gravel-only MAE at 20 mm. Both rely on the same mask family. I use a single mixture likelihood with 62% area and 38% thin-layer weight. Laplace scales are 3.80 × 1.60 = 6.08 pp for area and about 8.0 pp for thin-layer. The inflation reflects extrapolation below the lowest train F(20), 76.49%, and uncertainty about shape and burial. A weak, shared-image visual constraint is centered on the blind 36/58 with 14 pp SD. The resulting 20 mm medians are 26.0/63.5. [Coarse calibration and thin-layer controls](../codex2/audit.md#coarse-mass-and-edge-stress) · [Blind ranges](../blind/blind_coarse.md)
- **Curve between anchors.** F(0.063) is a broad positive prior centered on 1.7 pp for Münster and 5.8 pp for Lidl. I use a conditional Weibull between 0.063 and 20 mm in 70% of draws. Its rate follows the sampled 20 mm anchor and its slope comes from pooled visual or thin-layer shape templates with additional scatter. The other 30% perturb the same monotone template ratios. The thin-layer branch has partial weight at 2 and 6.3 mm, where hidden matrix and the larger calibration errors matter. All 13 gravel-rich train curves favored Weibull in best-fit EMD, which supports its shape as a starting point. Those fits supply no test-sieve calibration. [Curve family evidence](../codex2/audit.md#curve-family-and-fusion) · [Weibull definition](../codex2/directions.py) · [Matrix estimates](../fable3/fines_blindspots.md)
- **63 mm.** Münster uses a broad mixture around the edge-stressed area result 81.71, the thin-layer result 77.01, and a pooled ruler/visual center 78.5. Their mixture weights are 32/23/45 with SDs 8.5/10/10.5 pp. F(63) is constrained above F(20), with a weak positive dependence on F(20), and below 100. The larger error here follows from the few truncated clasts and the scarcity of train oversize. The Lidl and Audorfring draws fix F(63) at 100 based on the whole-view size ranges. [Edge stress and train support](../codex2/audit.md#coarse-mass-and-edge-stress) · [Ruler and mass balance](../fable2/redteam.md#3-per-soil-verdicts) · [Blind sizes](../blind/blind_coarse.md)

## Expected EMD

| Curve | Mean EMD | EMD p10–p90 | Excess vs Bayes | Paired MC SE | Excess p10–p90 | P(Bayes lower loss) |
| --- | --- | --- | --- | --- | --- | --- |
| Bayes | 13.749 | 10.35–17.53 | +0.000 | 0.000 | 0.00–0.00 | — |
| v3 | 13.935 | 10.55–17.69 | +0.187 | 0.002 | -0.53–0.89 | 63% |
| sandfix | 26.933 | 21.71–32.39 | +13.185 | 0.015 | 6.80–18.79 | 99% |
| v2 | 17.072 | 12.87–21.60 | +3.323 | 0.011 | -1.95–6.94 | 82% |

| Soil | Bayes | v3 | sandfix | v2 |
| --- | --- | --- | --- | --- |
| BS6-3 | 9.86 | 10.11 | 21.59 | 10.08 |
| Audorfring | 33.95 | 34.23 | 57.69 | 54.35 |
| Münster | 12.51 | 12.86 | 24.19 | 14.84 |
| BS10 | 10.69 | 10.85 | 21.33 | 11.53 |
| BS12 | 13.63 | 13.86 | 31.97 | 14.09 |
| KK 2-2 | 8.81 | 8.96 | 14.73 | 9.29 |
| KK 2-3 | 9.43 | 9.46 | 17.23 | 9.74 |
| KK 9-4 | 12.92 | 12.95 | 30.92 | 13.80 |
| KK 18-3 | 9.73 | 9.91 | 22.84 | 10.51 |
| Lidl | 15.95 | 16.16 | 26.85 | 22.48 |
| Seven sands | 10.72 | 10.87 | 22.94 | 11.29 |
| Three other soils | 20.81 | 21.09 | 36.24 | 30.56 |

The expected v3 minus Bayes gap across all possible seven-soil subsets ranges from 0.141 to 0.238 EMD.

## Loss by soil and sieve

| Soil | 0.002 | 0.0063 | 0.02 | 0.063 | 0.2 | 0.63 | 2 | 6.3 | 20 | 63 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.06 | 0.17 | 0.39 | 0.76 | 4.93 | 2.76 | 0.38 | 0.26 | 0.16 | 0.00 |
| Audorfring | 2.12 | 3.12 | 3.98 | 4.70 | 5.28 | 5.31 | 4.69 | 3.24 | 1.49 | 0.00 |
| Münster | 0.08 | 0.14 | 0.24 | 0.54 | 0.64 | 0.92 | 1.35 | 1.92 | 2.76 | 3.92 |
| BS10 | 0.06 | 0.17 | 0.39 | 0.76 | 4.20 | 2.88 | 1.03 | 0.73 | 0.49 | 0.00 |
| BS12 | 0.07 | 0.22 | 0.52 | 0.95 | 6.66 | 2.49 | 1.52 | 0.74 | 0.45 | 0.00 |
| KK 2-2 | 0.02 | 0.05 | 0.12 | 0.45 | 3.01 | 4.38 | 0.38 | 0.25 | 0.15 | 0.00 |
| KK 2-3 | 0.02 | 0.05 | 0.12 | 0.46 | 1.55 | 6.10 | 0.57 | 0.32 | 0.25 | 0.00 |
| KK 9-4 | 0.02 | 0.06 | 0.14 | 0.46 | 6.31 | 3.90 | 1.02 | 0.54 | 0.48 | 0.00 |
| KK 18-3 | 0.02 | 0.06 | 0.14 | 0.46 | 4.37 | 3.34 | 0.66 | 0.38 | 0.30 | 0.00 |
| Lidl | 0.24 | 0.48 | 0.81 | 1.07 | 1.31 | 2.07 | 3.18 | 4.12 | 2.68 | 0.00 |
| Mean per soil | 0.27 | 0.45 | 0.69 | 1.06 | 3.82 | 3.42 | 1.48 | 1.25 | 0.92 | 0.39 |

### Largest remaining individual decisions

| Soil | Sieve (mm) | Bayes expected loss | v3 excess |
| --- | --- | --- | --- |
| BS12 | 0.2 | 6.66 | +0.00 |
| KK 9-4 | 0.2 | 6.31 | +0.01 |
| KK 2-3 | 0.63 | 6.10 | +0.01 |
| Audorfring | 0.63 | 5.31 | +0.06 |
| Audorfring | 0.2 | 5.28 | +0.01 |
| BS6-3 | 0.2 | 4.93 | +0.15 |
| Audorfring | 0.063 | 4.70 | +0.00 |
| Audorfring | 2 | 4.69 | +0.09 |
| KK 2-2 | 0.63 | 4.38 | +0.06 |
| KK 18-3 | 0.2 | 4.37 | +0.00 |
| BS10 | 0.2 | 4.20 | +0.06 |
| Lidl | 6.3 | 4.12 | +0.14 |

### Largest expected gains from changing v3

| Soil | Sieve (mm) | v3 passing % | Bayes passing % | v3 excess |
| --- | --- | --- | --- | --- |
| Münster | 6.3 | 12.00 | 14.54 | +0.29 |
| BS6-3 | 0.2 | 26.13 | 23.12 | +0.15 |
| Lidl | 6.3 | 34.00 | 36.78 | +0.14 |
| KK 18-3 | 0.63 | 87.83 | 85.50 | +0.14 |
| BS12 | 2 | 94.00 | 95.46 | +0.10 |
| BS12 | 6.3 | 97.00 | 98.01 | +0.09 |
| Audorfring | 2 | 82.00 | 84.23 | +0.09 |
| BS10 | 0.63 | 90.11 | 88.33 | +0.09 |

## Predictive curves by sieve

| Soil | 0.002 | 0.0063 | 0.02 | 0.063 | 0.2 | 0.63 | 2 | 6.3 | 20 | 63 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.0 [0.0, 0.4] | 0.0 [0.0, 1.1] | 0.0 [0.0, 2.6] | 3.5 [1.8, 6.6] | 23.1 [10.3, 42.4] | 91.4 [79.4, 97.0] | 98.5 [96.9, 99.3] | 99.3 [98.4, 100.0] | 99.8 [98.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| Audorfring | 7.8 [3.2, 16.7] | 13.6 [6.1, 26.0] | 23.9 [12.8, 38.6] | 39.9 [25.7, 56.0] | 57.8 [40.0, 74.1] | 73.0 [52.5, 86.6] | 84.2 [63.2, 93.9] | 90.7 [75.8, 96.8] | 96.7 [89.6, 99.2] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| Münster | 0.0 [0.0, 0.5] | 0.0 [0.0, 0.9] | 0.0 [0.0, 1.7] | 1.7 [0.7, 4.1] | 3.1 [1.7, 5.7] | 5.3 [3.0, 8.8] | 8.9 [5.3, 14.0] | 14.5 [9.3, 21.5] | 26.0 [18.8, 36.5] | 79.3 [66.2, 91.3] | 100.0 [100.0, 100.0] |
| BS10 | 0.0 [0.0, 0.4] | 0.0 [0.0, 1.1] | 0.0 [0.0, 2.6] | 3.5 [1.8, 6.6] | 17.2 [7.1, 34.2] | 88.3 [76.2, 94.7] | 95.6 [91.2, 97.7] | 98.0 [94.3, 99.0] | 99.5 [95.9, 99.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| BS12 | 0.0 [0.0, 0.5] | 0.0 [0.0, 1.4] | 0.0 [0.0, 3.3] | 4.0 [2.0, 8.0] | 28.1 [10.9, 54.2] | 91.4 [80.5, 96.5] | 95.5 [88.2, 98.0] | 98.0 [94.6, 99.2] | 99.6 [96.2, 99.8] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| KK 2-2 | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.9] | 1.8 [0.9, 3.7] | 10.0 [3.6, 22.9] | 83.4 [65.9, 94.0] | 98.5 [96.9, 99.3] | 99.3 [98.5, 100.0] | 99.8 [98.9, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| KK 2-3 | 0.0 [0.0, 0.1] | 0.0 [0.0, 0.4] | 0.0 [0.0, 0.9] | 1.8 [0.9, 3.7] | 4.7 [1.9, 11.7] | 69.2 [46.8, 86.1] | 97.4 [95.0, 98.6] | 99.0 [97.6, 99.6] | 99.7 [98.2, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| KK 9-4 | 0.0 [0.0, 0.2] | 0.0 [0.0, 0.5] | 0.0 [0.0, 1.1] | 2.1 [1.1, 4.0] | 19.5 [5.8, 46.5] | 87.5 [69.8, 94.7] | 95.2 [91.0, 97.5] | 98.0 [95.6, 99.0] | 99.6 [96.4, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| KK 18-3 | 0.0 [0.0, 0.2] | 0.0 [0.0, 0.5] | 0.0 [0.0, 1.2] | 2.1 [1.1, 4.0] | 21.3 [9.7, 38.0] | 85.5 [72.2, 93.5] | 97.3 [94.5, 98.7] | 98.8 [97.2, 99.6] | 99.7 [97.8, 100.0] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| Lidl | 0.6 [0.0, 1.5] | 1.2 [0.0, 3.0] | 2.4 [0.0, 5.2] | 5.8 [3.3, 10.1] | 8.8 [5.2, 13.6] | 13.5 [7.1, 20.5] | 22.1 [10.8, 31.8] | 36.8 [20.7, 47.7] | 63.5 [53.9, 71.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |

### Sand size and sorting uncertainty

| Soil | Visual log-size weight | d50 median (mm) | d50 p10–p90 | Log10 sigma median | Sigma p10–p90 |
| --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.28 | 0.299 | 0.222–0.404 | 0.218 | 0.177–0.257 |
| BS10 | 0.23 | 0.325 | 0.245–0.431 | 0.195 | 0.155–0.235 |
| BS12 | 0.44 | 0.268 | 0.190–0.377 | 0.192 | 0.152–0.232 |
| KK 2-2 | 0.23 | 0.388 | 0.292–0.513 | 0.207 | 0.167–0.247 |
| KK 2-3 | 0.23 | 0.493 | 0.372–0.655 | 0.200 | 0.160–0.240 |
| KK 9-4 | 0.48 | 0.316 | 0.209–0.474 | 0.212 | 0.172–0.252 |
| KK 18-3 | 0.29 | 0.324 | 0.240–0.439 | 0.248 | 0.208–0.288 |

## Value of additional evidence

| Signal | Near-exact signal gain | Noisy signal gain |
| --- | --- | --- |
| Sand d50 per soil | 3.913 | 2.954 |
| Audorfring regime and matrix | 2.081 | 1.360 |
| Audorfring fines alone | 1.419 | 0.901 |
| Münster and Lidl matrix | 1.372 | 0.529 |
| Sand gravel tail F(2) | 0.809 | 0.467 |
| Münster and Lidl coarse anchors | 0.976 | 0.438 |
| Shared O scale bias | 0.307 | 0.247 |
| Sand fines per soil | 0.451 | 0.186 |
| Sand sorting per soil | 0.230 | 0.139 |
| Audorfring material regime | 0.279 | 0.121 |

## Sensitivity to evidence weights and curve assumptions

| Assumptions | Bayes | v3 | sandfix | v2 | Scenario median |
| --- | --- | --- | --- | --- | --- |
| Base (30k-draw recheck) | 13.733 | 13.916 | 26.941 | 17.075 | 13.733 |
| O only for sand size | 14.310 | 14.584 | 26.211 | 17.704 | 14.177 |
| 50% visual weight for sand size | 13.997 | 14.094 | 27.558 | 17.271 | 13.959 |
| Sand log10 widths +0.035 | 13.880 | 14.096 | 26.984 | 17.154 | 13.622 |
| Sand fines ×1.5 | 14.328 | 14.504 | 26.950 | 17.555 | 14.154 |
| S1-like sand scale in 10% of worlds | 14.428 | 14.557 | 28.029 | 17.746 | 14.393 |
| Audorfring clod regime 65% | 14.140 | 14.242 | 26.421 | 16.614 | 14.071 |
| Audorfring clod regime 95% | 13.533 | 13.755 | 27.200 | 17.305 | 13.518 |
| Coarse 20 mm map at uninflated scale | 13.545 | 13.726 | 26.852 | 16.911 | 13.535 |

## Which experiments would reduce the loss

The information table compares risk after updating the whole curve conditional on a simulated measurement. Conditional medians are fitted in quantile bins of the first set of draws and scored on the second. Near-exact signals retain some within-bin spread. The noisy column uses illustrative measurement errors, with no achieved-accuracy claim. Reductions are in mean EMD over ten soils and overlap across rows. Updating a curve using noisy evidence is worth doing only if the experiment demonstrates that its uncertainty or bias is small enough.

1. **Measure sand d50 at comparable optics, especially BS12, KK 9-4 and KK 2-3.** The noisy and near-exact gains are about **2.95 and 3.91 EMD** across ten. The noisy signal has log-SD \(\ln(1.10)\) on each soil. Use an independent physical-size measurement or second segmentation protocol with known sieve labels, correct \(mm\_px\), controlled blur, and whole-site holdout. Measure low-coverage BS12-like sands and both the coarser and finer KK 9-4 views with equal view weights. Check F(0.2) and F(0.63) explicitly. A check that only resolves the shared O bias at log-SD 0.05 has modeled gain **0.25**, because the site-specific errors remain.
2. **Measure Audorfring dispersed matrix and surviving clasts.** A 90%-accurate material-regime call plus estimates of F(0.063) and F(2) with 7/8 pp SD yields **1.36 EMD**. The model attributes only **0.12** to the regime call on its own. Quantify uncertainty in the mass of the clean, durable clasts with a point-count or full-frame outline and a thickness/visibility correction checked on allowed labeled cloddy and stony analogues. Quantitative evidence for F(0.063) alone is worth **0.90** at 7 pp SD under the assumed dependence among fine sieves. The useful outcome is a bound on matrix mass after dispersion. Another uncalibrated visual vote would leave most of that uncertainty.
3. **Measure visible and hidden matrix in Lidl and Münster.** A 2.5 pp SD fines proxy and 6 pp SD F(2) proxy across the two soils yield **0.53 EMD**. A stratified matrix-versus-stone area assay that excludes voids and coated stone facets can constrain F(2) and Lidl F(6.3). Check the inferred mass conversion on held-out labeled crushed or gravelly analogues. The largest same-model improvement from moving a v3 cell is Münster F(6.3), where the lower-tail estimate is mostly a shape judgment.
4. **Check the sand gravel tails, especially BS12 and BS10.** At 1.5 pp SD for F(2) the modeled value is **0.47 EMD**. Verify on full views which detected >2 mm regions are grains and which are clods, with matched scale and within-soil view replication. The gain comes from a consistent joint update to F(2), F(6.3) and F(20).
5. **Outline distinct Münster clasts and refine coarse anchors.** Resolving F(20) to 6 pp SD for Münster/Lidl and Münster F(63) to 7 pp SD has approximate gain **0.44 EMD**. Trace clasts near 63 mm across full frames, count each recurrent stone once, use the ruler and a perspective/axis correction, and exclude the ruler/card and tray from area. Record bounds on the censored clast dimensions and buried matrix. Münster F(63) alone carries **3.92 expected EMD on that soil**.

Under the single-factor stresses reported above the fixed Bayes CSV retains a small mean advantage over v3, roughly **0.10 to 0.27 EMD**. Those comparisons vary one assumption at a time. Given the predictive spread, the central result is that v3 is already close to a loss-optimal decision under the current evidence. Lack of a calibrated test-domain sand size and matrix measurements limits the strength of any ordering.

## Evidence inventory

**M** = measurement, such as apparent particle or area observations. **CM** = calibrated measurement, including a conversion calibrated or checked on labeled sites or soils. **V** = visual judgment. **P** = prior or a quantity inferred through an assumed shape. Mixed rows carry different types by band. Dashes indicate absent numeric estimates. All curves are percentage passing, and all d50 entries are millimeters. The table distinguishes precise numeric provenance from independent evidence.

### Size, sorting and the sand sieves

| Soil | O CM | O photo range M/CM | A CM | A photo range CM | B reported/replayed CM | Fable 2 visual V | Sandfix raw M | v2 P |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.316 | 0.298–0.400 | 0.300 | 0.294–0.311 | 0.290 / 0.292 | 0.25–0.27 | 0.435 | 0.30 |
| BS10 | 0.336 | 0.328–0.337 | 0.295 | 0.284–0.301 | 0.290 / 0.286 | 0.28–0.30 | 0.411 | 0.30 |
| BS12 | 0.308 | 0.276–0.358 | 0.258 | 0.242–0.275 | 0.240 / 0.244 | 0.21–0.24 | 0.375 | 0.26 |
| KK 2-2 | 0.399 | 0.387–0.403 | 0.364 | 0.351–0.377 | 0.370 / 0.384 | 0.34–0.36 | 0.506 | 0.37 |
| KK 2-3 | 0.490 | 0.475–0.496 | 0.418 | 0.407–0.436 | 0.520 / 0.520 | 0.48–0.52 | 0.623 | 0.49 |
| KK 9-4 | 0.315 | 0.229–0.483 | 0.346 | 0.318–0.396 | 0.350 / 0.339 | 0.30–0.33 | 0.585 | 0.35 |
| KK 18-3 | 0.339 | 0.276–0.345 | 0.342 | 0.330–0.361 | 0.340 / 0.337 | 0.28–0.30 | 0.431 | 0.34 |

O and A central rows use the saved/replayed values to 0.001 mm. The adjacent ranges are within-soil photo variation. B's reported KK 2-3 anchor is an area-weighted Cellpose median of about 0.575–0.578 mm on one tile times 0.9. It shares the Cellpose scale with O and the ACF width with A. The audit's second B numbers use an explicit inverse interpolation. KK 2-2 and 9-4 remain different from the reported values at two decimals. A's train/gravel LOSO scatter is ×1.40 and its SandSnap bias is ×1.62, with bias varying from ×1.24 to ×1.92 over the blur perturbation. KK 9-4's A photo median is 0.325 mm instead of the 0.346 mm mean. The raw sandfix d50 here is a volume-weighted detected-particle statistic. Native counts and uncorrected O sorting widths reuse the Cellpose detections. Opus 1's earlier per-photo area d50s for KK 9-4 were 0.34/0.32/0.55 mm, versus 0.48 mm if pooled. On BS6-3 the coarser 0.44 mm view contrasts with 0.33/0.34 mm on the other views. Degrading the existing imagery moved apparent size from 0.34 to 0.60 mm on BS6-3 and 0.33 to 0.51 mm on KK 18-3. Those are measurement diagnostics from the same photos. [Fable 1 A and B](../ideas_fable.md#a4-size-estimates-from-two-independent-code-only-measurements) · [Opus 1](../ideas_opus.md) · [Codex 2 replay](../codex2/audit.md#sand-size-estimates) · [Sand d50 synthesis](../experiments.md#sand-d50-mm-sieve-equivalent)

| Soil | O tile factor / linear CM | A1 / A4 CM | A1 ÷ 1.62 CM | S1 / S2 / S3 CM | 75/25 O/S1 P | O raw sigma M | Corrected sigma CM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.302 / 0.352 | 0.296 / 0.221 | 0.183 | 0.208 / 0.188 / 0.230 | 0.284 | 0.168 | 0.216 |
| BS10 | 0.321 / 0.360 | 0.300 / 0.222 | 0.185 | 0.209 / 0.180 / 0.199 | 0.298 | 0.135 | 0.183 |
| BS12 | 0.294 / 0.349 | 0.256 / 0.227 | 0.158 | 0.191 / 0.202 / 0.266 | 0.273 | 0.131 | 0.179 |
| KK 2-2 | 0.382 / 0.383 | 0.365 / 0.290 | 0.226 | 0.235 / 0.231 / 0.185 | 0.349 | 0.152 | 0.200 |
| KK 2-3 | 0.469 / 0.412 | 0.411 / 0.346 | 0.254 | 0.252 / 0.270 / 0.167 | 0.415 | 0.142 | 0.190 |
| KK 9-4 | 0.302 / 0.352 | 0.325 / 0.232 | 0.201 | 0.219 / 0.214 / 0.238 | 0.288 | 0.160 | 0.208 |
| KK 18-3 | 0.325 / 0.362 | 0.335 / 0.249 | 0.207 | 0.223 / 0.211 / 0.206 | 0.306 | 0.213 | 0.261 |

The variants share O masks or ACF/PSD features and several SandSnap sites. Their disagreement is transfer evidence. The factor and linear refits of O, the raw O spread, and its +0.048 width correction all reuse O detections. A1/A4 and A1 divided by its estimated mean bias reuse ACF. S1/S2 reread those widths on SandSnap. S3 uses the PSD and unstable optics. The O/S1 hedge is derived. A restricted mid-site S1 fit reads 0.25–0.30 mm across the sands. The superseded wrong-scale S1 reads 0.15–0.22 mm. S3 reads 0.33–0.52 or 0.17–0.27 mm across sands under the two blur settings. Opus's supplemental visual read put BS10 and KK 2-2 near 0.30–0.40 mm, KK 2-3 at least as coarse as Hatteras/Buxton (0.39–0.43 mm), and BS12 around 0.22–0.28 mm. Opus singled out 0.26–0.28 as a plausible BS12 hedge. Earlier visual reads were about 0.20–0.30 for BS6-3/BS12 and 0.50–0.70 for KK 2-3 in Fable 1, and 0.25–0.30 for BS12 and 0.50–0.80 for KK 2-3 by eye in Fable 2. Those are prominent grains, so the corrected equal-magnification comparison carries more weight. [Opus 2 per-soil calibration](../opus2/test_d50_estimates.csv) · [Derived alternatives](../opus2/recommended_d50.csv) · [Corrected Fable 2 visual panel](../fable2/redteam.md#correction-mm_px-scale)

| Soil | Gemini 2 F(0.2) P | Gemini 2 F(0.63) P | Fable 3 F(0.063) range P | Fable 2 superseded F(0.2) / F(0.63) CM/P |
| --- | --- | --- | --- | --- |
| BS6-3 | 36 | 93.5 | 1.5–7 | 34.9 / 95.5 |
| BS10 | 33 | 88 | 1.5–7 | 35.0 / 92.9 |
| BS12 | 42 | 89 | 2–9 | 46.6 / 92.7 |
| KK 2-2 | 21 | 85 | 0.5–3 | 20.7 / 91.0 |
| KK 2-3 | 13 | 72 | 0.5–3 | 8.8 / 77.4 |
| KK 9-4 | 22 | 82 | 1–4 | 23.5 / 89.2 |
| KK 18-3 | 24 | 87 | 1–4 | 26.2 / 92.5 |

The superseded Fable 2 sand rows used the wrong SandSnap scale. The old d50 centers in the table's soil order were 0.25/0.25/0.21/0.31/0.42/0.29/0.28. Their tails reused v2. The corrected Fable 2 candidate keeps v2 sand sizes, with prior changes of F(0.063) to 5 for BS10 and 6 for BS12. Fable 3's pellet and texture controls weakened that specific argument for raising fines. Gemini 2's entries are prior scenarios, partly site-geology motivated. Its proposed O bias of 20–45% and upward F(0.2) correction of 8–18 pp preceded or conflicted with the corrected O calibration. Fable 1's across-sand ranges of F(0.2) 7–35 and F(0.63) 70–93, and Opus 1's ranges 5–30 and 70–95, are visual/shape plausibility checks, not independent sieve data. [Fable 2 correction](../fable2/redteam.md#correction-mm_px-scale) · [Gemini 2](../gemini_round2.md) · [Fable 3 ranges](../fable3/fines_blindspots.md#1-fines-per-soil) · [Fable 1](../ideas_fable.md) · [Opus 1](../ideas_opus.md)

For sorting, the round-1 prior was generally 0.20–0.30 in log10 widths, with Fable suggesting 0.22–0.25 and illustrating 0.24. The 0.17–0.21 Cellpose widths in the synthesis were already shrunk. Raw O fits are in the table. The clean train analogue H616 yields 0.246 for a whole-curve fit and 0.201 for the conditional band. The SandSnap beach/dune wider panel reported median 0.144 and a 10th–90th range 0.09–0.19. Gemini 2's generic fluvial/outwash priors are 0.24–0.32/0.29–0.42, with an optional split width of 0.30/0.23. That geometry is used as motivation for a width stress. [Round 1 width sweep](../experiments.md) · [Sorting audit](../codex2/audit.md#tails-fines-and-the-three-fixed-rows) · [Opus calibration](../opus2/calibration.md#4-sorting-sigma) · [Gemini 2](../gemini_round2.md)

These are the Fable 2 texture fit ranges across features at each optical setting, all in mm. All are **CM diagnostics with failed transfer**. The last column spans the wrong-scale results and is superseded. LoG was only roughly scale-covariant and compressed the size range. N and G tracked the pixel detection floor, and E had little size information. The corrected site-held-out log RMS of 0.31–0.43 and the strong blur sensitivity do not justify a second absolute size likelihood.

| Soil | Native 0 px | Native 0.8 px | Native 1.4 px | 2× downscale, 0 px | 3× downscale, 0 px | Wrong-scale span |
| --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 0.233–0.281 | 0.178–0.235 | 0.122–0.165 | 0.230–0.250 | 0.303–0.341 | 0.108–0.291 |
| BS10 | 0.227–0.292 | 0.179–0.240 | 0.120–0.168 | 0.227–0.254 | 0.303–0.337 | 0.108–0.289 |
| BS12 | 0.221–0.261 | 0.164–0.220 | 0.111–0.151 | 0.214–0.237 | 0.296–0.344 | 0.096–0.291 |
| KK 2-2 | 0.244–0.306 | 0.194–0.267 | 0.133–0.190 | 0.225–0.277 | 0.317–0.346 | 0.124–0.309 |
| KK 2-3 | 0.270–0.360 | 0.219–0.299 | 0.160–0.220 | 0.270–0.317 | 0.330–0.357 | 0.142–0.343 |
| KK 9-4 | 0.235–0.276 | 0.178–0.238 | 0.124–0.165 | 0.223–0.248 | 0.305–0.343 | 0.108–0.294 |
| KK 18-3 | 0.235–0.280 | 0.184–0.243 | 0.129–0.172 | 0.233–0.260 | 0.308–0.348 | 0.114–0.292 |

[Fable 2 texture evidence](../fable2/redteam.md#correction-mm_px-scale) · [Corrected fit grid](../fable2/calfit_d50_mmpx.csv) · [Superseded fit grid](../fable2/calfit_d50.csv)

These Codex 1 values are q(0.2) / q(0.63) among detected grains, with each pair in percentage points. View ranges use the same volume weighting. The hard-cutoff fit varied 0.18, 0.22 and 0.26 mm; its ranges use a prior-dependent extrapolation. Counts, areas, and area×minor weights preserve the same underlying image detections. They demonstrate censoring and aggregation sensitivity and share the same bulk-passing limitations at 0.2 mm.

| Soil | Count M | Area M | Area×minor M | Photo ranges M | Hard-cutoff q(0.2) / q(0.63) M/P | Hard-cutoff d50 / sigma M/P |
| --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | 16.26 / 97.15 | 4.83 / 86.40 | 2.02 / 74.99 | 1.29–2.52 / 63.95–82.87 | 2.93–3.45 / 80.71–81.01 | 0.434–0.439 / 0.416–0.426 |
| BS10 | 11.61 / 98.84 | 3.65 / 96.09 | 1.58 / 93.07 | 1.35–1.70 / 92.75–93.62 | 0.49–0.88 / 92.48–92.75 | 0.409–0.416 / 0.284–0.301 |
| BS12 | 16.67 / 98.33 | 6.67 / 91.10 | 3.18 / 81.48 | 2.77–3.66 / 50.36–100.00 | 5.54–14.44 / 87.86–89.67 | 0.338–0.388 / 0.415–0.494 |
| KK 2-2 | 8.09 / 95.12 | 1.75 / 84.19 | 0.59 / 73.83 | 0.34–0.85 / 69.71–79.40 | 0.55–0.57 / 72.53–72.61 | 0.505–0.506 / 0.365–0.367 |
| KK 2-3 | 4.74 / 83.41 | 0.70 / 64.29 | 0.19 / 51.78 | 0.17–0.24 / 44.26–60.98 | 0.01–0.02 / 54.85–55.82 | 0.602–0.607 / 0.299–0.311 |
| KK 9-4 | 9.32 / 92.19 | 2.07 / 74.96 | 0.68 / 60.79 | 0.28–2.24 / 53.98–88.40 | 0.55–0.67 / 61.41–61.94 | 0.556–0.560 / 0.406–0.413 |
| KK 18-3 | 15.32 / 96.85 | 4.65 / 84.62 | 1.83 / 69.84 | 1.35–2.53 / 55.00–92.22 | 4.00–5.74 / 73.82–75.04 | 0.447–0.464 / 0.481–0.510 |

[Codex 1 diagnosis](../ideas_codex.md#diagnose-the-unseen-soils-by-sieve) · [Native audit tables](../codex/audit.txt)

At 0.002, 0.0063 and 0.02 mm, the sand and coarse predictions in the full rows below are priors or inherited train shapes. No reviewer provided a resolved measurement at those sieves. F(0.063) in sands also comes from a prior. Fable 1 suggested about 0.5 pp at 0.02 mm, nearly zero below and 1.5–3 pp at 0.063 mm. Opus 1 allowed more Airbus fines, about 4.5 pp versus 2.5 pp for KK. Most Round 1 rows use a small sub-sieve ratio, while Gemini 1 and the actual v3 use exact zeros. The finer labels for the train cases include four all-zero curves below 0.063 with 0.8–4.9 pp fines, and H615 and H368 with nonzero sub-sieves at 4.8 and 5.0 pp. [Fable 1 fines](../ideas_fable.md#2-clean-sand-fines-prior--gain-23-05-h-low-risk) · [Opus 1 fines](../ideas_opus.md) · [Fable 3 convention](../fable3/fines_blindspots.md#22-zeros-below-0063-mm-about-03-on-the-mean-score-nearly-free) · [Train labels](../../Training_labels_updated.csv)

### Coarse evidence and ranges

Codex 1's coarse screens give F(2)/F(6.3)/F(20). The raw coverage, anchored and odds transforms and the PLS path are diagnostics using overlapping images, training data and masks. Nonmonotone and out-of-range raw entries retain their published values here to show extrapolation. The incumbent includes repair/blending and reappears in sandfix, v2 or related rows.

| Soil | Raw linear CM | Anchored CM | Bounded odds CM | Raw PLS CM | Incumbent CM/P |
| --- | --- | --- | --- | --- | --- |
| BS6-3 | 97.6 / 93.2 / 96.0 | 100.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 | 99.8 / 101.0 / 99.1 | 97.8 / 97.8 / 97.8 |
| BS10 | 95.7 / 91.6 / 96.0 | 98.0 / 98.1 / 100.0 | 98.1 / 97.9 / 100.0 | 81.1 / 89.2 / 95.6 | 88.4 / 90.4 / 95.8 |
| BS12 | 91.0 / 92.9 / 96.0 | 93.1 / 99.6 / 100.0 | 93.6 / 99.5 / 100.0 | 82.0 / 90.2 / 96.4 | 86.5 / 91.5 / 96.2 |
| KK 2-2 | 97.5 / 93.1 / 96.0 | 99.8 / 99.9 / 100.0 | 99.8 / 99.9 / 100.0 | 101.5 / 101.5 / 98.7 | 98.1 / 98.1 / 98.1 |
| KK 2-3 | 97.4 / 93.0 / 96.0 | 99.8 / 99.7 / 100.0 | 99.8 / 99.7 / 100.0 | 96.9 / 98.8 / 98.0 | 96.5 / 96.5 / 97.0 |
| KK 9-4 | 97.2 / 92.8 / 96.0 | 99.6 / 99.5 / 100.0 | 99.6 / 99.4 / 100.0 | 87.9 / 93.4 / 96.8 | 92.6 / 93.1 / 96.4 |
| KK 18-3 | 97.5 / 93.1 / 96.0 | 99.9 / 99.9 / 100.0 | 99.9 / 99.9 / 100.0 | 94.9 / 97.8 / 98.1 | 95.8 / 95.8 / 97.1 |
| Audorfring | 56.0 / 70.3 / 90.5 | 56.7 / 72.6 / 92.6 | 58.9 / 72.1 / 90.9 | 56.9 / 73.6 / 90.9 | 56.5 / 71.9 / 90.7 |
| Münster | 19.7 / 9.4 / -16.2 | 18.8 / 0.2 / -51.3 | 21.4 / 18.6 / 14.9 | 14.7 / -21.3 / -6.1 | 9.1 / 9.1 / 9.1 |
| Lidl | 19.8 / 19.6 / 59.2 | 18.9 / 12.3 / 50.3 | 21.4 / 26.0 / 54.7 | 4.2 / 38.2 / 78.5 | 12.0 / 19.6 / 59.2 |

[Coarse screen](../codex/coarse_screen.txt) · [Interpretation and coverage ranges](../ideas_codex.md#diagnose-the-unseen-soils-by-sieve)

| Soil and sieve | Reported estimate or range | Type and dependence |
| --- | --- | --- |
| Audorfring 0.002, 0.063 | Clay-size proxy 8–15. Blind F(0.063) 25–55 (80%), Fable 2 35–55, Fable 3 25–50 (40 center), Opus 1 till 25–40 and mixed analogues 18–28, Gemini 1 center 12 | V/P. Fable rounds reuse the same views. The blind operator provides a separate reading. The earlier low fines and high till scenarios use different material hypotheses. |
| Audorfring 0.2–2 | Blind F(2) 70–91 (80%). Fable 1 F(2) 75–90 in diagnosis and 72 in hedge. Fable 2 puts about 80% belief above 85. Opus 1 mixed 47–63, till 65–80 and small-change center ~65. Fable 3 suggests 60/76/87 at 0.2/0.63/2 | V/P. Several train analogues recur. Fable 3 adds protocol and stone-appearance evidence from the same tray. |
| Audorfring 2, 6.3, 20, 63 | Raw over-sieve coverage 42.4/20.4/3.2/0%. Blind F(20) 90–99 (80%). Fable 3 estimates real gravel about 7–10% and F(6.3)/F(20) 93/98. Largest seen clean stones are approximately 35–40 mm. Opus 1's small-shift idea F(6.3) ~80 | M for coverage and approximate axes, V/P for mass. Even the dry surface coverage includes clods. Incumbent F(20) 90.70 is an alternate regime measurement proxy. |
| Münster 0.063, 2 | Blind 0.5–6 and 6–25 (80%). Fable 3 fines 0.5–3. Thin-layer F(2) 8.88 | V/P for range, CM for F(2). Several F(2) judgements reuse the thin-layer geometry. |
| Münster 6.3, 20 | Thin-layer 9.94/23.69. Raw area CDF at 20 is 26.744 and bias-corrected 24.000. Area×minor gives about 10 at 20. Blind F(20) 22–52 (80%) | M/CM for mask conversions, V for blind. Area and thin-layer use the same masks with different mass assumptions. |
| Münster 63 | Raw pooled area 89.045, area×minor about 76, thin-layer 77.01. Per-view area CDF 85.83–100, edge stress 78.80–85.83 at fixed visible area (mean 81.71). Ruler/mass balance 70–79. Blind 65–92 (80%). Gemini 2 76–82 (best 76). Gemini 1 point 45 and earlier range 15–55 in its note, withdrawn as 15–65 in Gemini 2 | M/CM for projected geometry and mask transforms, V/P for mass and edge-model uncertainty. Four >63 mm masks, 73.4% of their detected area touching the crop edge. Recurring clasts share one tray. |
| Lidl 0.063 | Opus 1 typical base course 2–5. Blind 3–10 (80%), dust estimate 4–8. Fable 3 4–11 with optional center 6.5. A no-hydrometer scenario puts the three smaller sieves at 0 | V/P. General base-course grading and a reporting rule are priors. The Fable 2 and 3 profiles share views and material readings. |
| Lidl 2, 6.3 | Opus 1 typical F(2) 15–30. Fable 2 visual mid-band 20–28 / 33–40. Blind F(2) 15–33 (80%). Thin-layer 15.12/19.90 | V/P for visual bounds and CM for thin-layer. Range is wider than a single mass-conversion output. |
| Lidl 20, 63 | Opus 1 typical F(20) 55–75. Raw pooled area 68.28 at 20, bias-corrected 65.54. Thin-layer 62.78 at 20 and 100 at 63. Blind F(20) 44–74 (80%) and 40–47 mm largest visible length. Fable 2 F(20) ~63 inherits map support | M/CM for dimensions and maps, V/P for the visual band and F(63) judgment. The maps share masks; agreement at 20 has one calibration family. |

[Opus 1 coarse observations](../ideas_opus.md#16-non-sands-12-private-but-about-45-each) · [Fable 1 mixed-clod hedge](../ideas_fable.md) · [Fable 2 rows and ruler](../fable2/redteam.md#3-per-soil-verdicts) · [Blind coarse estimates](../blind/blind_coarse.md) · [Gemini 2 revision](../gemini_round2.md) · [Fable 3](../fable3/fines_blindspots.md) · [Codex 2 physical audit](../codex2/audit.md#coarse-mass-and-edge-stress)

For the sand tails, the full rows show the Opus 1b coverage-based proposals, the Fable 1 clod-aware proposals, and the Gemini 1 priors. Those are the three inputs to the v2/v3 sand tail medians. Opus 1a inherits the older coarse anchors. The same coarse masks show 0–6.7% surface coverage >2 mm, with no >20 mm detections in the seven sands. Those are surface observations. Fable 1's clod-removal proposal implied 96–98% at 2 mm for BS10/BS12. Opus 1 gave a high-passing KK scenario of at least 98% based on >2 mm coverage at most 0.4%. These are shared-mask interpretations with uncertain clod survival. This is especially important for BS12, where the Opus, Gemini and Fable 1 F(2) points are about 89.9, 94 and 97. [Tail replay](../codex2/audit.md#tails-fines-and-the-three-fixed-rows) · [Original masks](../codex/audit.txt) · [Fable 1 clod evidence](../ideas_fable.md)

### Full reported curves

| Source in the table | Type by band and lineage |
| --- | --- |
| Original | CDF from calibrated train texture/particle model (CM), with inherited fine shape (P). The three non-sand rows are identical to sandfix. [Original CSV](../../submission.csv) |
| Sandfix | Sand 0.2/0.63 are censored native area×minor CDF proxies (M with P anchors). Fine priors and the coarse map are inherited. Non-sands are Original. [CSV](../../submission_sandfix.csv) · [Brief](../brief.md) |
| Opus 1a / 1b | Two O-based sand reconstructions with different priors and coarse treatment (sand CM/P, tails CM/P). Audorfring is Sandfix. The Münster and Lidl rows are Opus visual/physical priors and the same across 1a/1b. [1a](../opus/candidate_v2_k0.9.csv) · [1b](../opus/candidate_recommended.csv) · [Opus 1](../ideas_opus.md) |
| Fable 1 | A/B-based sand reconstruction (CM/P), visual/coarse-prior tail and non-sand rows (V/P). A and B are related. [CSV](../fable/candidate_fable.csv) · [Report](../ideas_fable.md) |
| Gemini 1 | Prior curves (P), photo/geotechnical plausibility. Gemini 2 supersedes its Münster F(63) guess and revises the two sand middle sieves as listed above. [Report](../ideas_gemini.md) |
| v2 | Derived decision (P with CM/V inputs). Sand uses the median O/A/B and the shared round-1 tail guesses. Audorfring uses a rounded older fusion. Münster and Lidl combine old judgements and mask estimates. [CSV](../../submission_v2.csv) · [Consolidation](../experiments.md) |
| Opus 2 | Changes the sand middle sieves with calibrated O size/sorting (CM/P). Keeps v2 tails/fines and non-sand rows, which are duplicated by v2. [CSV](../opus2/candidate_calibrated.csv) |
| Fable 2 | Corrected candidate. Sand sizes and tails derive from v2, with revised prior fines for BS10 and BS12. Coarse rows V/P with correlated physical measurements for the anchors. [CSV](../fable2/candidate_fable2.csv) · [Correction](../fable2/redteam.md#correction-mm_px-scale) |
| Blind | V/P. Separate blinded reader using the same test photos and supplied train analogues. No submission or reviewer rows used. [Report](../blind/blind_coarse.md) |
| Fable 3 | V/P for the new Audorfring row and fines ranges. Same review lineage and test views as Fable 2 with new controls. [Report](../fable3/fines_blindspots.md) |
| v3 | Derived decision (CM/V/P inputs). Size pools O and the corrected Fable 2 visual estimate equally on log scale. Sorting shrinks the Opus correction 50% toward 0.22. Shares the sand tails with v2 and reuses Round 2 coarse reads. The exact CSV is the comparator. [Round 2 outcome](../brief_round2.md) · [Generator](../../src/final3.py) · [CSV](../../submission_v3.csv) |

All full-curve cells below come from the indicated source, rounded for display to at most four decimals. The 200 mm field is the endpoint convention. The copied source files retain their original precision. Identical non-sand rows in Original/Sandfix, Opus 1a/1b, and Opus 2/v2 appear once per pair.

| Soil | Source | 0.002 | 0.0063 | 0.02 | 0.063 | 0.2 | 0.63 | 2 | 6.3 | 20 | 63 | 200 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BS6-3 | Original | 5.8898 | 13.4271 | 30.6335 | 56.5858 | 73.4999 | 89.6324 | 97.8017 | 97.8017 | 97.8017 | 100 | 100 |
| BS6-3 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 6.8753 | 74.593 | 97.8017 | 97.8017 | 97.8017 | 100 | 100 |
| BS6-3 | Opus 1a | 0 | 0.8 | 1.8 | 4 | 17.5097 | 91.4723 | 97.8017 | 97.8017 | 97.8017 | 100 | 100 |
| BS6-3 | Opus 1b | 0 | 0.9 | 2.025 | 4.5 | 17.7469 | 93.7861 | 98.6508 | 98.8008 | 98.8008 | 100 | 100 |
| BS6-3 | Fable 1 | 0 | 0.15 | 0.9 | 3.27 | 26.82 | 90.4 | 98 | 99.2 | 99.8 | 100 | 100 |
| BS6-3 | v2 | 0 | 0.175 | 1.05 | 3.5 | 23.659 | 91.9002 | 98.7 | 99.2 | 99.8 | 100 | 100 |
| BS6-3 | Opus 2 | 0 | 0.175 | 1.05 | 3.5 | 20.5929 | 90.8288 | 98.7 | 99.2 | 99.8 | 100 | 100 |
| BS6-3 | Fable 2 | 0 | 0.175 | 1.05 | 3.5 | 23.659 | 91.9 | 98.7 | 99.2 | 99.8 | 100 | 100 |
| BS6-3 | v3 | 0 | 0 | 0 | 3.5 | 26.1257 | 92.9836 | 98.7 | 99.2 | 99.8 | 100 | 100 |
| BS6-3 | Gemini 1 | 0 | 0 | 0 | 2.5 | 34 | 92 | 99 | 100 | 100 | 100 | 100 |
| BS10 | Original | 5.2741 | 12.0235 | 27.4313 | 50.6708 | 65.8167 | 80.2629 | 88.3853 | 90.4025 | 95.8436 | 100 | 100 |
| BS10 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 6.315 | 82.6029 | 88.3853 | 90.4025 | 95.8436 | 100 | 100 |
| BS10 | Opus 1a | 0 | 0.8 | 1.8 | 4 | 11.4211 | 84.0638 | 88.3853 | 90.4025 | 95.8436 | 100 | 100 |
| BS10 | Opus 1b | 0 | 0.9 | 2.025 | 4.5 | 12.4403 | 88.6539 | 93.2132 | 94.4973 | 95.8436 | 100 | 100 |
| BS10 | Fable 1 | 0 | 0.15 | 0.9 | 3.27 | 26.32 | 88.56 | 96 | 98.4 | 99.6 | 100 | 100 |
| BS10 | v2 | 0 | 0.175 | 1.05 | 3.5 | 23.0873 | 89.393 | 96 | 98 | 99.5 | 100 | 100 |
| BS10 | Opus 2 | 0 | 0.175 | 1.05 | 3.5 | 13.6186 | 89.7397 | 96 | 98 | 99.5 | 100 | 100 |
| BS10 | Fable 2 | 0 | 0.25 | 1.5 | 5 | 24.27 | 89.5 | 96 | 98 | 99.5 | 100 | 100 |
| BS10 | v3 | 0 | 0 | 0 | 3.5 | 18.9143 | 90.1135 | 96 | 98 | 99.5 | 100 | 100 |
| BS10 | Gemini 1 | 0 | 0 | 0 | 2.5 | 40 | 92 | 96 | 98 | 99.5 | 100 | 100 |
| BS12 | Original | 3.1431 | 7.547 | 16.9555 | 40.6086 | 65.7156 | 77.344 | 86.5031 | 91.5459 | 96.2303 | 100 | 100 |
| BS12 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 7.5952 | 71.4089 | 86.5031 | 91.5459 | 96.2303 | 100 | 100 |
| BS12 | Opus 1a | 0 | 0.8 | 1.8 | 4 | 24.3802 | 83.8913 | 86.5031 | 91.5459 | 96.2303 | 100 | 100 |
| BS12 | Opus 1b | 0 | 0.9 | 2.025 | 4.5 | 15.5136 | 87.3292 | 89.8908 | 95.6236 | 96.2303 | 100 | 100 |
| BS12 | Fable 1 | 0 | 0.15 | 0.9 | 3.59 | 35.26 | 92.57 | 97 | 98.8 | 99.7 | 100 | 100 |
| BS12 | v2 | 0 | 0.175 | 1.05 | 3.5 | 30.8549 | 90.3546 | 94 | 97 | 99.5 | 100 | 100 |
| BS12 | Opus 2 | 0 | 0.175 | 1.05 | 3.5 | 16.8779 | 90.2929 | 94 | 97 | 99.5 | 100 | 100 |
| BS12 | Fable 2 | 0 | 0.3 | 1.8 | 6 | 32.599 | 90.455 | 94 | 97 | 99.5 | 100 | 100 |
| BS12 | v3 | 0 | 0 | 0 | 3.5 | 28.3577 | 91.3685 | 94 | 97 | 99.5 | 100 | 100 |
| BS12 | Gemini 1 | 0 | 0 | 0 | 2.5 | 28 | 88 | 94 | 97 | 99.5 | 100 | 100 |
| KK 2-2 | Original | 6.091 | 14.2783 | 36.8304 | 72.2269 | 91.3019 | 96.7452 | 98.0505 | 98.0505 | 98.0505 | 100 | 100 |
| KK 2-2 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 5.5485 | 73.6958 | 98.0505 | 98.0505 | 98.0505 | 100 | 100 |
| KK 2-2 | Opus 1a | 0 | 0 | 0.75 | 2.5 | 7.2019 | 85.3571 | 98.0505 | 98.0505 | 98.0505 | 100 | 100 |
| KK 2-2 | Opus 1b | 0 | 0 | 0.75 | 2.5 | 6.7629 | 86.2534 | 98.7752 | 98.9252 | 98.9252 | 100 | 100 |
| KK 2-2 | Fable 1 | 0 | 0.08 | 0.45 | 1.57 | 14.33 | 81.9 | 98 | 99.2 | 99.8 | 100 | 100 |
| KK 2-2 | v2 | 0 | 0.1 | 0.6 | 2 | 12.8748 | 84.6338 | 98.8 | 99.2 | 99.8 | 100 | 100 |
| KK 2-2 | Opus 2 | 0 | 0.1 | 0.6 | 2 | 8.5003 | 83.2344 | 98.8 | 99.2 | 99.8 | 100 | 100 |
| KK 2-2 | Fable 2 | 0 | 0.1 | 0.6 | 2 | 12.875 | 84.634 | 98.8 | 99.2 | 99.8 | 100 | 100 |
| KK 2-2 | v3 | 0 | 0 | 0 | 2 | 11.4825 | 85.2634 | 98.8 | 99.2 | 99.8 | 100 | 100 |
| KK 2-2 | Gemini 1 | 0 | 0 | 0 | 2 | 32 | 91 | 99 | 100 | 100 | 100 | 100 |
| KK 2-3 | Original | 5.9503 | 13.9483 | 35.9793 | 70.5578 | 89.1921 | 94.5095 | 96.523 | 96.523 | 97.038 | 100 | 100 |
| KK 2-3 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 5.1704 | 52.3874 | 96.523 | 96.523 | 97.038 | 100 | 100 |
| KK 2-3 | Opus 1a | 0 | 0 | 0.75 | 2.5 | 3.6346 | 71.9372 | 96.523 | 96.523 | 97.038 | 100 | 100 |
| KK 2-3 | Opus 1b | 0 | 0 | 0.75 | 2.5 | 3.5885 | 72.9691 | 98.0115 | 98.1472 | 98.1472 | 100 | 100 |
| KK 2-3 | Fable 1 | 0 | 0.08 | 0.45 | 1.51 | 7.35 | 68.84 | 97 | 98.8 | 99.7 | 100 | 100 |
| KK 2-3 | v2 | 0 | 0.1 | 0.6 | 2 | 5.6823 | 68.0853 | 97.5 | 98.8 | 99.7 | 100 | 100 |
| KK 2-3 | Opus 2 | 0 | 0.1 | 0.6 | 2 | 3.9332 | 70.4646 | 97.5 | 98.8 | 99.7 | 100 | 100 |
| KK 2-3 | Fable 2 | 0 | 0.1 | 0.6 | 2 | 5.682 | 68.085 | 97.5 | 98.8 | 99.7 | 100 | 100 |
| KK 2-3 | v3 | 0 | 0 | 0 | 2 | 4.6243 | 68.5066 | 97.5 | 98.8 | 99.7 | 100 | 100 |
| KK 2-3 | Gemini 1 | 0 | 0 | 0 | 1.5 | 14 | 75 | 97.5 | 99.5 | 100 | 100 | 100 |
| KK 9-4 | Original | 4.1056 | 10.9812 | 26.1548 | 47.0194 | 66.3089 | 83.744 | 92.5752 | 93.1017 | 96.4157 | 100 | 100 |
| KK 9-4 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 5.5938 | 58.2341 | 92.5752 | 93.1017 | 96.4157 | 100 | 100 |
| KK 9-4 | Opus 1a | 0 | 0 | 0.75 | 2.5 | 6.6719 | 76.4451 | 92.5752 | 93.1017 | 96.4157 | 100 | 100 |
| KK 9-4 | Opus 1b | 0 | 0 | 0.75 | 2.5 | 15.2446 | 91.5909 | 96.0376 | 96.3576 | 96.4157 | 100 | 100 |
| KK 9-4 | Fable 1 | 0 | 0.08 | 0.45 | 1.59 | 16.06 | 81.62 | 95 | 98 | 99.5 | 100 | 100 |
| KK 9-4 | v2 | 0 | 0.1 | 0.6 | 2 | 14.5252 | 83.5886 | 95 | 98 | 99.5 | 100 | 100 |
| KK 9-4 | Opus 2 | 0 | 0.1 | 0.6 | 2 | 17.92 | 88.0871 | 95 | 98 | 99.5 | 100 | 100 |
| KK 9-4 | Fable 2 | 0 | 0.1 | 0.6 | 2 | 14.525 | 83.589 | 95 | 98 | 99.5 | 100 | 100 |
| KK 9-4 | v3 | 0 | 0 | 0 | 2 | 18.6436 | 87.4953 | 95 | 98 | 99.5 | 100 | 100 |
| KK 9-4 | Gemini 1 | 0 | 0 | 0 | 2 | 18 | 80 | 95 | 98.5 | 100 | 100 | 100 |
| KK 18-3 | Original | 4.1867 | 12.099 | 31.9414 | 59.7509 | 75.6365 | 85.7002 | 95.8431 | 95.8431 | 97.0773 | 100 | 100 |
| KK 18-3 | Sandfix | 0.5 | 1.1 | 2.5 | 5 | 6.6615 | 68.4425 | 95.8431 | 95.8431 | 97.0773 | 100 | 100 |
| KK 18-3 | Opus 1a | 0 | 0 | 0.75 | 2.5 | 18.4774 | 88.8854 | 95.8431 | 95.8431 | 97.0773 | 100 | 100 |
| KK 18-3 | Opus 1b | 0 | 0 | 0.75 | 2.5 | 15.139 | 88.4872 | 97.6716 | 97.8216 | 97.8216 | 100 | 100 |
| KK 18-3 | Fable 1 | 0 | 0.08 | 0.45 | 1.61 | 17.52 | 84 | 96.5 | 98.6 | 99.65 | 100 | 100 |
| KK 18-3 | v2 | 0 | 0.1 | 0.6 | 2 | 16.1129 | 87.0305 | 97.7 | 98.6 | 99.65 | 100 | 100 |
| KK 18-3 | Opus 2 | 0 | 0.1 | 0.6 | 2 | 20.1265 | 83.3182 | 97.7 | 98.6 | 99.65 | 100 | 100 |
| KK 18-3 | Fable 2 | 0 | 0.1 | 0.6 | 2 | 16.113 | 87.031 | 97.7 | 98.6 | 99.65 | 100 | 100 |
| KK 18-3 | v3 | 0 | 0 | 0 | 2 | 21.767 | 87.8252 | 97.7 | 98.6 | 99.65 | 100 | 100 |
| KK 18-3 | Gemini 1 | 0 | 0 | 0 | 2 | 25 | 87 | 98 | 99.5 | 100 | 100 | 100 |
| Audorfring | Sandfix | 4.5873 | 9.6637 | 21.3037 | 35.9823 | 45.0786 | 50.8947 | 56.4835 | 71.9484 | 90.6969 | 100 | 100 |
| Audorfring | Opus 1b | 4.5873 | 9.6637 | 21.3037 | 35.9823 | 45.0786 | 50.8947 | 56.4835 | 71.9484 | 90.6969 | 100 | 100 |
| Audorfring | Fable 1 | 6 | 11 | 21 | 34 | 48 | 62 | 72 | 82 | 94 | 100 | 100 |
| Audorfring | v2 | 4.6 | 9.7 | 21 | 34 | 45 | 51 | 60 | 76 | 92 | 100 | 100 |
| Audorfring | Fable 2 | 7 | 12 | 24 | 42 | 64 | 83 | 91 | 95 | 98 | 100 | 100 |
| Audorfring | v3 | 7.5 | 13 | 24 | 40 | 57 | 71 | 82 | 89 | 96 | 100 | 100 |
| Audorfring | Gemini 1 | 1.5 | 3 | 6.5 | 12 | 24 | 42 | 60 | 76 | 92 | 100 | 100 |
| Audorfring | Blind | 10 | 17 | 26 | 40 | 57 | 71 | 82 | 89 | 96 | 100 | 100 |
| Audorfring | Fable 3 | 7.5 | 13 | 24 | 41 | 60 | 76 | 87 | 93 | 98 | 100 | 100 |
| Münster | Sandfix | 0.4245 | 1.1563 | 2.6093 | 4.3274 | 6.3869 | 9.1188 | 9.1188 | 9.1188 | 9.1188 | 83.2151 | 100 |
| Münster | Opus 1b | 0.2 | 0.4 | 0.8 | 1.5 | 2.5 | 3.5 | 5 | 9 | 22 | 88 | 100 |
| Münster | Fable 1 | 0.3 | 0.6 | 1 | 1.5 | 2.5 | 4 | 6 | 9 | 20 | 78 | 100 |
| Münster | v2 | 0.2 | 0.4 | 0.8 | 1.5 | 2.5 | 4 | 6 | 10 | 24 | 83 | 100 |
| Münster | Fable 2 | 0.2 | 0.4 | 0.8 | 1.5 | 3 | 5 | 8 | 13 | 27 | 77 | 100 |
| Münster | v3 | 0 | 0 | 0 | 1.7 | 3 | 5.5 | 8 | 12 | 26 | 79 | 100 |
| Münster | Gemini 1 | 0 | 0 | 0 | 1 | 2.5 | 4.5 | 7 | 12 | 22 | 45 | 100 |
| Münster | Blind | 0.4 | 0.7 | 1.1 | 1.8 | 3 | 6 | 12 | 20 | 36 | 80 | 100 |
| Lidl | Sandfix | 0.2952 | 0.6008 | 1.434 | 2.6583 | 3.9492 | 6.62 | 11.9793 | 19.6168 | 59.1813 | 100 | 100 |
| Lidl | Opus 1b | 0.3 | 0.6 | 1.4 | 3 | 5 | 8 | 13 | 22 | 60 | 100 | 100 |
| Lidl | Fable 1 | 0.5 | 1 | 2 | 4 | 7 | 10 | 16 | 25 | 62 | 100 | 100 |
| Lidl | v2 | 0.3 | 0.6 | 1.4 | 3.2 | 5.5 | 9 | 14 | 23 | 63 | 100 | 100 |
| Lidl | Fable 2 | 0.5 | 1 | 2 | 4.5 | 8 | 13 | 21 | 33 | 63 | 100 | 100 |
| Lidl | v3 | 0.6 | 1.3 | 2.8 | 5.5 | 9 | 14 | 23 | 34 | 63 | 100 | 100 |
| Lidl | Gemini 1 | 0 | 0.5 | 1.5 | 3.5 | 6.5 | 11 | 18 | 30 | 65 | 100 | 100 |
| Lidl | Blind | 0.8 | 1.8 | 3.2 | 5.5 | 9 | 14 | 23 | 37 | 58 | 100 | 100 |

## Reproduction

From the workspace root, run `python -X utf8 -B research/codex3/model.py`. It uses NumPy and SciPy on CPU, fixes the random seeds, prints the risk tables and writes [candidate_bayes.csv](candidate_bayes.csv). The expected-loss check uses the serialized candidate values. The script checks all sampled curves, the candidate schema and bounds, and the loss for a perfect match and for a one-percentage-point error at each sieve. [Model code](model.py) · [Memory checkpoint](MEMORY_CHECKPOINT.md)

An independent 25,000-draw replay with a direct sieve-by-sieve loss calculation returned 13.719/13.899/26.907/17.033 EMD for Bayes/v3/sandfix/v2. Its largest median difference from the saved candidate was 0.248 pp. The candidate has the template's exact header and soil order. All 110 values pass the finite, bounded, monotone and endpoint checks. SHA-256 of the candidate is `b1e8050e56524c10697a5a6a6a29d6e99516f4ad1388fc057f552ab22ec6f183`. The 21 pre-existing root CSV and `src/*.py` hashes matched after the run.

