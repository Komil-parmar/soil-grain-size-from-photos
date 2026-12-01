# opus7: the seven sands (d50, sorting, lab reporting) — FINAL

Scripts and outputs are in `research/opus7/`. I did not touch `src/`, `cache/`, `ext/` code or any `submission_*.csv`, and I
submitted nothing. The deliverable rows are in **`sand_rows.csv`** (7 sands × 11 sieves).

## 0. Bottom line

1. **The ×1.2 per-sand d50 floor is not an estimator problem. No image cue can break it on the calibration data.**
   - On SandSnap, the out-of-fold residuals of every photo cue I have are 0.77–0.99 correlated. The cues are the CNN, a new
     dense scale-space granulometry, a blob-size estimator and Cellpose O (`f03_stack.py`).
   - Stacking them gives no gain: the CNN alone has a LOO rms of 0.060 log10 (×1.15) on d50 0.25–0.6, and every stack is 0.061–0.063.
   - So the error is shared by every image method: the sample-specific mismatch between what the photo shows and what the
     sieve reports (or label noise).
   - **Getting to 4–5 EMD per sand from photos is not achievable with this evidence.** My honest expected error per private
     sand is 7.7–9.3 EMD.
2. **Gains came from the two non-photo levers: an exact public-score constraint, and modelling the lab's reporting.**
   - My rows beat v11 by 0.3–0.5 EMD per private sand under every posterior variant I tried (§4).
   - The changes from v11 are mainly F(0.2) down 1–4 points for KK18-3 / KK9-4 / KK2-2 / BS10, F(0.63) −4.7 for KK2-3, and
     +3.9 for BS12.
3. **Fable's DIN-interpolation hypothesis (coordinator's question).**
   - I model it in the forward model, with P = 0.65. I do not apply it as a post-hoc transform.
   - Applying it to v11's rows (`me/v11_interp.csv`) double-counts the broadening. That set is the worst of all candidates,
     about 1 EMD per sand worse than v11, under every variant, including P(interp) = 1. Details in §3.
4. **What the scores pin down.** v8 and v9 differ only in the sand rows, so the public sand(s) must satisfy an exact equation.
   - If BS6-3 is the public sand (P ≈ 0.5–0.93 depending on who you ask), its reported values satisfy
     **F(0.2) + min(F(0.63), 82.4) ≈ 102.5, with F(0.2) ≥ 20.1**, whatever the curve shape (§2).
   - That makes BS6-3's d50 ≈ 0.35 mm. A shared "all sands ×0.7–0.8 finer" world is ruled out outright.

## 1. Photo evidence: what is new and how it was validated

### 1a. Sharpness: the test photos are sharper than the calibration tiles (`t02_edgesharp.py`, `vis/panel_test_vs_ss.jpg`)
- Metric: the edge sigma from max gradient / step height at the strongest edges.
  - Test sands: 0.49–0.62 px.
  - Opus5's "hf" tiles, which O and the CNN were calibrated on: median 0.75 px, and 95 % are above 0.62.
  - Opus5's "f45" tiles (a fixed 0.45 px blur) have a median of 0.59, which matches the test.
- The hf matching statistic was confounded by sensor noise and grain content. It blurred 99 % of the tiles, yet they end up softer than the test.
- CNN (opus5 tag c), re-applied out-of-fold to f45 tiles (`t04_cnn_sharp.py`, `t05_cnn_sharp_an.py`):
  - It reads 5.3 % lower than on hf tiles.
  - Against the labels it reads −4.3 % overall and −5.4 % on d50 0.25–0.6.
- But blurring the *test* photos by 0.3–1.0 px moves the CNN by only −3 % to +2 %.
  - So the f45 effect is mostly SandSnap sensor noise, which iPhone denoising removes.
  - Net correction: ×1.025 ± 0.025 on the CNN half, i.e. ×1.012 on the opus5 d50. The shared-offset prior carries a 0.06 log10 sd anyway.

### 1b. A new, dense cue: scale-space granulometry with no segmentation (`f01_scalespace.py`, `f02_ssmodel.py`)
- Features: the LoG bright-blob and dark-pore energy spectra, and blob density and radius. They are computed on all 1,362
  SandSnap tiles in both blur regimes and on the test photos.
- On SandSnap, LOO rms is 0.109–0.114 log10 (correlation 0.64–0.68), worse than the CNN.
- On the test, they read 0.20–0.33 mm, 25–40 % finer than the CNN. They are also strongly blur-sensitive: +40–70 % with 1 px
  of blur, against ≈0 for the CNN.
- This is the same transfer failure opus5 saw with texture features, and calibrating in the sharpness-matched f45 regime
  reduces it only slightly.
- The public constraint (§2) independently rules out sands this fine: every public-sand world would need dl ≈ +7 instead of +0.5.
- So texture is excluded for absolute size. It ranks the test sands in the same order as the CNN (BS12 < BS10 ≈ BS6-3 <
  KK18-3 ≈ KK9-4 ≈ KK2-2 < KK2-3).

### 1c. Cellpose is a biased sample, not a size-truncated one (`t01_segscale.py`, `vis/segscale_*.jpg`)
- cpsam segments only 2–24 % of the area on sharp test crops, at any upsampling (×2 to ×8), and it picks bright, isolated grains.
- A size-only detection-probability model below 0.25 mm would not correct that, so I dropped the idea.
- Grain count density per mm² is unusable for the same reason: detection is incomplete and depends on brightness.

### 1d. Sorting: no image cue on SandSnap (`f04_sorting.py`)
- The width of the LoG energy spectrum and the spread of blob radii correlate 0.10 / 0.07 with sieve sigma.
- Sorting therefore comes from opus5's O spread s (SandSnap-calibrated, weak), a regional prior, and the public scores.
- Relative evidence that is consistent across cues: BS6-3 and KK18-3 are the broadest; BS10, BS12 and KK2-3 are the narrowest.

### 1e. Per-photo heterogeneity (KK9-4)
- CNN per photo: 0.359 / 0.340 / 0.443. O per photo: 0.38 / 0.29 / 0.48.
- The other sands agree photo to photo within about 10 %.
- Modelled as 0.06 log10 of extra width on KK9-4 (a mixture), on top of its true sorting.

## 2. Public scores as evidence (`p01_post.py`, `p02_worlds.py`)
- v8 → v9 changed only the sand rows, by a ×1.22 d50 shift. Hence Σ over public sands of [EMD(v9) − EMD(v8)] = 3 × 0.17 =
  **0.51 ± 0.03**, from rounding alone.
- Per sand, that difference is an exact function of the reported T(0.2) and T(0.63); every other sieve differs by under 0.02.
- **BS6-3 alone public.** The equation is 0.5·[clip(2T₀.₂ − 46.65, ±7.09) + clip(2T₀.₆₃ − 157.33, ±7.43)] = 0.51.
  - This needs T(0.2) > 20.1, and T(0.2) + T(0.63) ≈ 102.5 while T(0.63) ≤ 82.4.
  - Hence d50 ≈ √(0.2·0.63) ≈ 0.35 mm for any symmetric sand-fraction curve.
  - Fable7's nine-score BS6-3 fit (25.3 / 77.2) lies on this line. In true lognormal terms it implies d50 0.345 with a true
    width of 0.295 if reports are interpolated (0.331 if exact), i.e. broad.
- **BS12 + KK9-4 public.** Only the sum is constrained. "Both narrow" gives 0.72, which is excluded at ±0.05.
- **Any world.** A shared shift of the sands ×0.7–0.8 finer than v8 gives about +7 per public sand. This is excluded, and with
  it the texture scale and Gemini's "finer sands".
- I used codex9's world weights, which are already conditioned on all scores, and applied only the within-world likelihood.
  A variant with BS6-3 public at 0.9 (fable7, and codex9 reweighted by v11) changes the private rows by ≤ 1.6 points.

## 3. Lab reporting: interpolation, without double counting
- Forward model:
  - The true sand fraction is lognormal (true width σ) between F(0.063) and F(2).
  - With probability 0.65, the reported F(0.2) and F(0.63) are linear-in-log interpolations from 0.125/0.25 and 0.5/1 mm;
    otherwise they are exact.
  - One lab is assumed for all seven sands.
  - The public constraint acts on the reported values. The data leave P(interp) at 0.62, uninformative.
- I set P = 0.65 rather than 0.8 because labs often read fraction limits off a spline-smoothed curve, which is close to exact.
- **The widths fed in are true widths:**
  - SandSnap d16/d84 come from dense (US, ¼–½ φ) sieve stacks, so opus5's s→σ calibration is near-true.
  - H616's 0.20 band fit is a *reported* width, so the regional prior is discounted to a true width of 0.19.
  - Prior mean = ½(s + 0.03) + ½·0.19, sd 0.05, plus the KK9-4 heterogeneity.
- v11's rows already encode broad reported widths (0.23–0.30, from H616 and borehole priors). Interpolating them again
  broadens twice.
  - Under P(interp) = 1: me/v11_interp 9.35 vs v11 8.77 vs mine 8.46 (private six, `final_check.csv`).
  - Under the main posterior: 10.06 vs 9.08 vs 8.60.
- Effect inside my rows: interpolation adds about 1.5 points to F(0.2) and removes 1–2 from F(0.63) relative to exact
  values at the same true width.

## 4. Final per-sand values (`final_summary.csv`, main posterior; `sand_rows.csv` rows)

d50 is the median of the sand fraction. σ is the true log10 width. The 80 % intervals are posterior.

| sand | d50 | d50 80 % | σ true | σ 80 % | F(0.2) row / 80 % | F(0.63) row / 80 % |
|---|---|---|---|---|---|---|
| BS6-3 (likely public) | 0.349 | 0.300–0.424 | 0.23 | 0.17–0.30 | 21.2 / 13–27 | 81.4 / 73–93 |
| BS10 | 0.363 | 0.288–0.451 | 0.18 | 0.11–0.25 | 15.8 / 6–26 | 85.8 / 72–97 |
| BS12 | 0.312 | 0.247–0.377 | 0.18 | 0.12–0.25 | 24.0 / 11–37 | 90.5 / 81–98 |
| KK2-2 | 0.415 | 0.312–0.551 | 0.20 | 0.13–0.26 | 10.5 / 4–21 | 76.6 / 58–95 |
| KK2-3 | 0.549 | 0.415–0.725 | 0.18 | 0.12–0.25 | 4.4 / 2–9 | 59.2 / 39–84 |
| KK9-4 | 0.395 | 0.310–0.473 | 0.21 (incl. mixture) | 0.15–0.28 | 14.3 / 6–23 | 78.7 / 67–93 |
| KK18-3 | 0.358 | 0.283–0.445 | 0.21 | 0.15–0.28 | 17.9 / 8–28 | 83.3 / 71–95 |

Rows:
- They are the per-sieve mean of two posterior-median sets:
  - p04, pooled over 9 prior variants: sorting rule, P(interp) of 0 / 0.65 / 1, shared size ×0.9 / ×1.1, fines ×1.6;
  - p05, shared sorting across sands, BS6-3 public at 0.9, and fable7's broad BS6-3 fit as a soft observation.
- Because EMD is convex, the mean scores no worse than the average of the two sets.
- Conventions kept: zeros below 0.063 mm, F(0.063) 2.0–4.6 %, F(2) 98–98.8, F(6.3) 99.2–99.5, F(20) 99.8–99.9.

Change from v11 at 0.063 / 0.2 / 0.63 mm:

| sand | 0.063 | 0.2 | 0.63 |
|---|---|---|---|
| BS6-3 | +0.4 | −4.5 | −2.2 |
| BS10 | +0.6 | −1.0 | 0.0 |
| BS12 | +0.6 | −0.1 | +3.9 |
| KK2-2 | +0.2 | −2.2 | −0.6 |
| KK2-3 | +0.3 | −1.4 | −4.7 |
| KK9-4 | +0.2 | −3.2 | +2.4 |
| KK18-3 | +0.4 | −4.0 | +0.2 |

Expected EMD on the private six, by posterior (`final_check.csv`; fresh draws, independent of the draws that built the rows):

| candidate | p04 main | p04 opus5 width rule | p04 P(interp)=1 | p05 broad BS6-3 |
|---|---|---|---|---|
| **opus7 sand_rows** | **8.60** | **8.90** | **8.46** | **8.58** |
| v8 | 8.99 | 9.14 | 8.76 | 8.75 |
| v11 | 9.08 | 9.18 | 8.77 | 8.83 |
| fable7 private-sand transform | 9.18 | 9.18 | 8.75 | 8.87 |
| me/v11_interp | 10.06 | 9.77 | 9.35 | 9.49 |

Per sand under p04 main (opus7 / v11): BS10 8.8 / 8.9, BS12 8.5 / 9.2, KK2-2 9.3 / 9.6, KK2-3 9.0 / 9.5, KK9-4 7.8 / 8.5,
KK18-3 8.3 / 8.9. These posteriors are my own models, so the comparison favours my rows. Its value is that the ranking holds
across sorting rules, reporting conventions, size shifts and the broad-BS6-3 evidence.

**BS6-3 is probably public, so its row affects only the public score.** If the coordinator's full-score model has a BS6-3 row
(fable7: 2.9 / 25.3 / 77.2 / 97.5, which satisfies the §2 equation), prefer that one. Mine uses only the v8/v9 contrast.

## 5. What did not work, and why
- **Multi-cue fusion** (count density, pore/edge statistics, Cellpose, CNN): their residuals are 0.77–0.99 correlated, so fusion gives no gain (§0).
- **Scale-space and texture for absolute size:** transfer failure on the sharp test photos, ruled out by the scores (§1b).
- **A Cellpose detection-probability model:** detection depends on brightness and isolation, not on size (§1c).
- **An image sorting cue:** none correlates with sieve σ on SandSnap (§1d).

## 6. Caveats
- The world weights come from codex9 and fable7. If the BS12 + KK9-4 world were true, those two sands would be public and
  BS6-3 private. The rows are a mixture over worlds, so they remain valid.
- True widths remain the softest input: an 80 % interval of about ±0.07 per sand, and a ~0.04 shared uncertainty.
  - In the broadest prior I scored, the opus5 rule max(0.2, s + 0.03) with sd 0.064, my rows still win: 8.90 vs v11 9.18.
    The "glacial 0.22" variant in `final_robust_scores.csv` gives 8.39 vs 8.68.
  - I did not score a world where every true width is about 0.28 (v11-like). There v11 would likely be closer.
    The scores give such breadth only for BS6-3, through fable7's fit.
- The lognormal sand fraction with a gravel tail from F(2) is assumed throughout. The §2 equation itself does not depend on the curve shape.
