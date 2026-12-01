# Red-team review of candidate v2 (Fable pass 2)

All work is in `research/fable2/`. Nothing in `src/`, `cache/` or any submission CSV was touched. Nothing was submitted.
CPU only. Proposed rows are in `research/fable2/candidate_fable2.csv` (built by `candidate_fable2.py`); it is a research file, not a submission.

## 0. Bottom line

> **Superseded in part.** Item 3 below, the sand rows in sections 3 and 6, and the SandSnap numbers in section 4 used the wrong
> SandSnap scale column. See "Correction: mm_px scale" at the end: the sand d50 values of v2 are kept.

1. **v2 cannot be right as it stands.** Taken as truth, v2 does not reproduce our three known public scores (62.3 / 39.7 / 47.7)
   for any of the 120 possible public triples; the best triple misses by 12.9 points. Details in section 1.
2. **Audorfring is the row most likely to be badly wrong (about 60 points).** The lumps are dried clods of a cohesive, sandy-silty soil
   (glacial till), not stones. v2 has F(2 mm) = 60; it should be about 91.
3. **The sand d50 values in v2 are probably 15–25 % too coarse.** Three weak but independent lines point the same way; none points the other way.
   This is not proven. The decisive check is the Opus agent's run of the v2 estimators (Cellpose, ACF) on the labelled SandSnap sands.
4. **The pixel scale is verified.** A ruler in one Münster photo and the tray width in 27 photos confirm both ppm values to a few percent.
5. Lidl has visibly more fine matrix than v2 allows; Münster needs only a small change.

## 1. What the three known public scores imply

Grey area, flagged: this uses the scores of our three past, honest submissions. No new submission was made and no label is recovered,
but it is leaderboard feedback. Drop this section if the team reads "no leaderboard probing" strictly; items 2, 4 and 5 above stand without it.

Facts (scripts `lb_consistency.py`, `lb_scan2/3/4.py`, `lb_pairs.py`):
- `submission.csv` and `submission_sandfix.csv` differ only on the 7 sands, by 62–122 points per sand. The blend is their exact mean.
- So, over the public sands only: sum(err_orig − err_sandfix) = 67.8 and sum(err_blend − err_sandfix) = 24.0.
  The sandfix rows of the three public soils have a total error of 119.1.
- Under v2-as-truth, the sandfix error of any three soils is at most 80 (26.8 mean, against 39.7 observed).

Which worlds fit, using a log-normal sand family around v2 (d50 scale 0.4–1.6, sigma 0.10–0.40, fines 0.5–40 %):

| Public set | Fits? | What it requires |
|---|---|---|
| 3 sands | No (best miss 7–9) | Not reachable with any clean or silty sand curve tried. |
| 2 sands + 1 other | Yes | Sands near v2 or 10–20 % finer (e.g. BS12 + KK 9-4), and the other soil's sandfix row wrong by 45–65. Or sands at half of v2's d50 with very tight sorting, and the other soil wrong by ~26. |
| 1 sand + 2 others | Yes | The sand near v2 (KK 18-3, BS6-3 or BS10 fit within 4), and the two other soils' sandfix rows wrong by 88–105 in total. |

Reading: in every world where the sands look anything like v2, **at least one of Audorfring / Münster / Lidl is wrong by 45 or more
in the sandfix file**. v2 moved those rows by only 5.7, 16.8 and 6.9. The till curve proposed below puts the Audorfring sandfix row 60–65 off,
which is exactly the size the arithmetic asks for.

Check on the proposed candidate (section 6): 5 public triples reproduce the three scores within 5 points and 11 within 8; all contain Audorfring.
For v2 the count is 0 and 0. The candidate was set from the photos, not fitted to these scores.

What a 9.x public score implies: a model trained on the 24 train soils reached it, so the public non-sand soil(s) have train-like curves.
A till-like Audorfring (close to train soils G190, H617, H126) fits that; a curve with 40 % gravel does not.

## 2. Scale reference: the ppm values hold

- **Ruler.** `iPhone14_HPC_Münster_BS6_9,0-10m (5).JPG` contains a wooden ruler (crop: `vis/ruler.png`).
  Tick period 14.45–14.66 px/mm against the nominal 13.942. The ruler lies on top of the stones, about 10 mm nearer the lens
  (216 mm working distance from the EXIF focal lengths), which accounts for the +4 %.
- **Tray.** The same black tray is in almost every test photo (`tray.py`). Inner width: 208.5 ± 0.5 mm in 18 iPhone 16 photos
  (using 19.525) and 203.5–206 mm in the clean iPhone 14 photos (using 13.942). The two phones agree within 2 %.
- Consequence: a ppm error cannot explain a sand-size bias. Sand surface height in the tray could shift scale by a few percent at most.

Within-soil consistency: the photos of one soil are the same tray contents re-mixed (the same stones recur in all Münster and Audorfring photos).
Texture statistics vary by 1–4 % between photos of a sand (7 % for KK 9-4, whose third photo is coarser). Photos are not independent samples.

## 3. Per-soil verdicts

Rows are cumulative % passing at 0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63 mm.

| Soil | Verdict | Proposed row | Change vs v2 (EMD) |
|---|---|---|---|
| Audorfring | **Change** | 7, 12, 24, 42, 64, 83, 91, 95, 98, 100 | 61.3 |
| Testfeld Lidl WHV | Change (moderate) | 0.5, 1, 2, 4.5, 8, 13, 21, 33, 63, 100 | 13.0 |
| Münster BS6 | Small change | 0.2, 0.4, 0.8, 1.5, 3, 5, 8, 13, 27, 77 | 7.8 |
| Airbus BS12-5bis8 | Change | d50 0.21 (was 0.26), fines 6 % (was 3.5) | 10.7 |
| Airbus BS10-4bis7 | Change | d50 0.25 (was 0.30), fines 5 % | 8.7 |
| Airbus BS6-3 | Change | d50 0.25 (was 0.30) | 7.4 |
| KK 18-3 | Change | d50 0.28 (was 0.34) | 7.8 |
| KK 9-4 | Change | d50 0.29 (was 0.35) | 7.3 |
| KK 2-2 | Change | d50 0.31 (was 0.37) | 7.1 |
| KK 2-3 | Change | d50 0.42 (was 0.49) | 6.2 |

Sand sigma (0.22) and gravel tails are kept from v2: no evidence found to move them.

### Audorfring: change
- Native crops (`vis/aud_c1.jpg`, `vis/aud_c3.jpg`): every lump is matte, dusty and the same grey as the matrix, with sand grains set in a fine
  groundmass and shrinkage cracks between aggregates. The "matrix" is 0.5–2 mm pellets of the same material. These are clods.
- Real stones are few: one rounded 35 mm pebble and some quartz pieces, a few percent of the area. They recur in all five photos.
- Same-scale comparison with train (`vis/cmp_audorf.jpg`): the cloddy train soils G190, H617, H126, H030 have F(2) = 91–98 and F(0.063) = 35–68.
- Proposed row is a blend of a typical north-German till and those train soils. Least certain value: F(0.063), plausible range 35–55.
- Confidence that F(2) > 85: about 80 %. With an absolute-error metric the best answer at that confidence is the till curve itself, not a midpoint.

### Lidl: moderate change
- Crushed granite, stones to about 45 mm, clearly coarser than every train gravel at the same scale (`vis/cmp_lidl.jpg`). F(20) ≈ 63 stands.
- Three of the four photos show large patches of fine matrix (`vis/all_lidl.jpg`); the material has segregated in the tray.
  It looks like a 0/45 base-course grading, whose mid-band is about F(2) 20–28, F(6.3) 33–40. v2 has 14 and 23.
- The train gravels show the same thing: their labels are much finer than their surfaces look (H183: F(6.3) = 66).

### Münster: small change
- Largest stones measured against the ruler: 78 × 100 mm, about 70 × 85 mm and about 85 mm; three stones are retained on 63 mm, roughly 1.5 kg.
  With 5–7 kg in the tray that gives F(63) = 70–79, so 77 rather than 83.
- A little more sand and fine gravel than v2, because a natural cobble gravel with 6 % passing 2 mm is unusual and sand is visible in the gaps.
- Low confidence either way. If Münster is in the public set and a train-based model scored well on it, the truth is far sandier than both rows.

### The seven sands: d50 down by about 15–20 %
Evidence, in order of weight:
1. **Labelled visual comparison** (`vis/sscmp1–3.jpg`): SandSnap tiles resampled to 19.5 px/mm next to test crops at equal magnification.
   In SandSnap the grains one sees are about 1.4–1.6 × the sieved d50. BS12 looks no coarser than Wells Beach (d50 0.22);
   KK 18-3 and 9-4 sit between Wells Beach and Indiana Dunes (0.31); KK 2-2 ≈ La Porte/Hatteras (0.35–0.39); KK 2-3 ≈ Kitty Hawk (0.42).
2. **New estimators calibrated on SandSnap** (section 4) give 0.63–0.85 × v2. Their absolute numbers are not trustworthy, but the sign agrees.
3. **Public-score arithmetic** (section 1) is neutral to mildly in favour of finer sands; it never favours coarser.

Against: by eye the grains in BS12 are 0.25–0.3 mm and in KK 2-3 0.5–0.8 mm, which is what v2 used. The SandSnap comparison says exactly
this reading is biased towards the prominent grains, as are Cellpose masks and the estimators anchored on them.

Fines: BS12 and BS10 form clods and hold finger tracks, which a 3.5 %-fines sand does not do well. Raised to 6 % and 5 %. Weak evidence, small cost.

## 4. New estimator results

Four estimators without Cellpose or ACF (`est.py`), each as a per-photo median over 256 px tiles:
LoG scale-spectrum peak (L), number density of local maxima (N), grey opening granulometry (G), edge density (E).

**Scale check on the test photos themselves** (downscale by 1.5, 2, 3; a valid size estimator keeps its value in mm):

| Estimator | Result |
|---|---|
| L | Passes roughly: +19 % drift over a 3× downscale. But compressive: BS12 0.26 mm, KK 2-3 0.35 mm. |
| N, G | Fail: nearly constant in pixels, so mm values triple. Floor-bound. |
| E | No size signal. |

**Calibration on train** (`cal.py`, `cal_train.csv`): unusable for sands. All train soils with d50 below about 2 mm sit on the same floor
(L ≈ 2.2 px, N ≈ 5.5 px), and the resolvable ones are broad gravels.

**Calibration on SandSnap** (`calss.py`, `calfit.py`, `calfit_d50.csv`; tiles resampled to 19.5, 9.8 and 6.5 px/mm with 0–1.4 px blur, leave-one-site-out):

| Setting | LOSO rms error in d50 | Test-sand d50 range |
|---|---|---|
| 19.5 px/mm, no blur, all features | 15 % (max 40 %) | 0.22–0.31 mm |
| 19.5 px/mm, 0.8 px blur | 15 % | 0.16–0.23 mm |
| 19.5 px/mm, 1.4 px blur | 17 % | 0.10–0.15 mm |
| 9.8 px/mm (test downscaled 2×), no blur | 23 % | 0.23–0.29 mm |
| 6.5 px/mm (test downscaled 3×) | 20 % | 0.24–0.28 mm |

Caveats that keep this from being a measurement:
- The answer depends strongly on the assumed blur, and the test features lie outside the SandSnap feature range at the same nominal ppm
  (test L = 5.6 px; SandSnap 9.2 px), so this is extrapolation.
- The estimators put KK 2-3 at 0.15–0.34 mm although its grains are plainly 0.5 mm and more. They read intra-grain texture on these speckled glacial sands.
- Soil ranking is stable across all settings: BS12 finest, then BS6-3 ≈ BS10 ≈ KK 9-4 ≈ KK 18-3, then KK 2-2, then KK 2-3. Same order as v2.

**Sorting.** SandSnap sigma (log10 units) is 0.09–0.25. No estimator predicts it better than the mean (LOSO rms 0.039 against a spread of 0.038).
Sorting cannot be read from these images with these tools; 0.22 stays as a prior. The Airbus samples are composites over several
depth samples ("4bis7"), which argues against going narrower.

**Moisture and colour for silt content.** Not pursued: test photos are grey and bright, train photos brown, so colour does not transfer.

## 5. Ranked further experiments

1. **Run the v2 estimators O and A on SandSnap in the test regime** (Opus is on it). It gives the bias factor for the sand d50 directly.
   If they over-read sieved d50 by 15–30 % there, adopt the finer sands; if they are unbiased, keep v2's d50.
2. **Decide Audorfring by one more independent look** at `vis/aud_c1.jpg` and `vis/cmp_audorf.jpg`. This is the largest single change (61 points).
3. **Check the SandSnap scale column.** `mm_px2 = mm_px × c` with c from 0.29 to 2.1. The visual comparison in section 3 rests on it.
4. **Lidl fine-matrix area fraction**: segment matrix against stones in the four photos to firm up F(2) and F(6.3).
5. **Münster mass balance**: outline every stone above 40 mm once (they recur in all five photos) and estimate mass from the three axes.
6. Sand gravel tails: count real stones against clods per photo. Low value (1–3 points per sand).

## 6. Candidate rows

`research/fable2/candidate_fable2.csv`:

```
                          0.002 0.0063 0.02 0.063  0.2  0.63    2   6.3    20   63
HPC_Airbus BS6-3            0.0   0.2   1.0   3.5  34.9  95.5  98.7  99.2  99.8  100
HPC_Audorfring              7.0  12.0  24.0  42.0  64.0  83.0  91.0  95.0  98.0  100
HPC_Muenster_BS6_9_0-10m    0.2   0.4   0.8   1.5   3.0   5.0   8.0  13.0  27.0   77
HPC_Airbus BS10-4bis7       0.0   0.2   1.5   5.0  35.0  92.9  96.0  98.0  99.5  100
HPC_Airbus BS12-5bis8       0.0   0.3   1.8   6.0  46.6  92.7  94.0  97.0  99.5  100
HPC_Kleinkummerfeld 2-2     0.0   0.1   0.6   2.0  20.7  91.0  98.8  99.2  99.8  100
HPC_Kleinkummerfeld 2-3     0.0   0.1   0.6   2.0   8.8  77.4  97.5  98.8  99.7  100
HPC_Kleinkummerfeld 9-4     0.0   0.1   0.6   2.0  23.5  89.2  95.0  98.0  99.5  100
HPC_Kleinkummerfeld 18-3    0.0   0.1   0.6   2.0  26.2  92.5  97.7  98.6  99.6  100
HPC_Testfeld Lidl WHV       0.5   1.0   2.0   4.5   8.0  13.0  21.0  33.0  63.0  100
```

## 7. Prize-eligibility notes

- Section 1 uses past public scores (grey area, see there).
- SandSnap is external labelled data about other sands, not about the test soils; used with the user's approval per the coordinator.
- The Audorfring, Lidl and Münster rows are hand-set from the photos plus general geotechnical priors (till and base-course gradings).
  No published curve for any test soil was looked up. Hand-set rows may be an issue if the rules require a fully reproducible model.
- The ruler photo carries the HPC logo; I used only the ruler scale and did not search for the firm's project data.

## Correction: mm_px scale

The coordinator found that the SandSnap column `mm_px2` is not a physical scale (the factor `c` differs between tiles of one photo).
The correct tile scale is `mm_px`. I redid both SandSnap-dependent parts with it (`sscmp_mmpx.py`, `calss_mmpx.py`, `calfit_mmpx.py`;
outputs `vis/sscmp1–3_mmpx.jpg`, `est_sandsnap_mmpx.parquet`, `calfit_d50_mmpx.csv`).

**Result: the case for finer sands is withdrawn. Keep v2's sand d50 values.**

### Visual comparison at equal magnification (corrected)
With the right scale, the visible grains in SandSnap are about 1.15–1.3 × the sieved d50 (it was 1.4–1.6 with the wrong column).

| Test sand | Looks like | d50 by comparison (mm) | v2 d50 | Factor vs v2 |
|---|---|---|---|---|
| Airbus BS12-5bis8 | Jockeys Ridge (0.21) / Wells Beach (0.22), slightly coarser | 0.21–0.24 | 0.26 | 0.87 |
| Airbus BS6-3 | a little coarser than Wells Beach | 0.25–0.27 | 0.30 | 0.87 |
| Airbus BS10-4bis7 | between Wells Beach and La Porte (0.35) | 0.28–0.30 | 0.30 | 0.97 |
| KK 18-3 | finer than La Porte | 0.28–0.30 | 0.34 | 0.85 |
| KK 9-4 | slightly finer than La Porte | 0.30–0.33 | 0.35 | 0.90 |
| KK 2-2 | La Porte (0.35) | 0.34–0.36 | 0.37 | 0.95 |
| KK 2-3 | Kitty Hawk (0.42) to Plymouth Rock (0.49), or coarser | 0.48–0.52 | 0.49 | 1.00 |

Mean factor 0.92. A by-eye match is good to about ±15 %, so this is **not distinguishable from 1.0**. At most it hints that
BS12, BS6-3 and KK 18-3 could be about 10 % finer than v2 (cost if true: about 4 EMD on each of those three).

### Leave-one-site-out calibration of the new estimators (corrected)
| Setting | LOSO rms error in ln(d50) | Test-sand d50 range (mm) |
|---|---|---|
| 19.5 px/mm, no blur | 0.31–0.37 | 0.22–0.36 |
| 19.5 px/mm, 0.8 px blur | 0.32–0.36 | 0.16–0.30 |
| 19.5 px/mm, 1.4 px blur | 0.32–0.35 | 0.11–0.22 |
| 9.8 px/mm, no blur (test downscaled 2×) | 0.34–0.36 | 0.21–0.32 |
| 6.5 px/mm (test downscaled 3×) | 0.37–0.43 | 0.30–0.36 |

- The spread of ln(d50) across the 10 sites is about 0.45, so an error of 0.31–0.43 is **almost no skill**. The 15 % error reported in
  section 4 was an artefact of the wrong scale column.
- The estimates still swing by a factor of two with the assumed blur.
- **These estimators give no usable d50 and no bias factor.** LoG scale peak, blob number density, opening granulometry and edge density
  are a negative result for this problem. Only their soil ranking (BS12 finest, KK 2-3 coarsest) is stable, and it matches v2.
- Sorting: still no skill (LOSO rms 0.041–0.048 against a between-site spread of 0.048). Sigma 0.22 stays a prior.

### Corrected bias factor relative to v2
| Source | Factor on v2 d50 | Weight |
|---|---|---|
| Labelled visual comparison | 0.92 (0.85–1.00 per sand), ±15 % | weak |
| New texture estimators | not usable | none |
| Public-score arithmetic (section 1) | 0.9–1.1 fits; with a till-like Audorfring, v2's own sands fit | weak |

Best estimate: **1.0, with 0.9 not excluded.** The Opus run of the v2 estimators on SandSnap with `mm_px` remains the deciding check.

### Corrected candidate
`candidate_fable2.csv` was rebuilt with v2's sand d50 values. It now differs from v2 only in:

| Soil | Change | EMD vs v2 |
|---|---|---|
| Audorfring | till curve 7, 12, 24, 42, 64, 83, 91, 95, 98, 100 | 61.3 |
| Testfeld Lidl WHV | 0.5, 1, 2, 4.5, 8, 13, 21, 33, 63, 100 | 13.0 |
| Münster | 0.2, 0.4, 0.8, 1.5, 3, 5, 8, 13, 27, 77 | 7.8 |
| Airbus BS12-5bis8 | fines 6 % (was 3.5) | 2.6 |
| Airbus BS10-4bis7 | fines 5 % (was 3.5) | 1.7 |
| Other five sands | none | 0 |

```
                          0.002 0.0063 0.02 0.063  0.2  0.63    2   6.3    20   63
HPC_Airbus BS6-3            0.0   0.2   1.0   3.5  23.7  91.9  98.7  99.2  99.8  100
HPC_Audorfring              7.0  12.0  24.0  42.0  64.0  83.0  91.0  95.0  98.0  100
HPC_Muenster_BS6_9_0-10m    0.2   0.4   0.8   1.5   3.0   5.0   8.0  13.0  27.0   77
HPC_Airbus BS10-4bis7       0.0   0.2   1.5   5.0  24.3  89.5  96.0  98.0  99.5  100
HPC_Airbus BS12-5bis8       0.0   0.3   1.8   6.0  32.6  90.5  94.0  97.0  99.5  100
HPC_Kleinkummerfeld 2-2     0.0   0.1   0.6   2.0  12.9  84.6  98.8  99.2  99.8  100
HPC_Kleinkummerfeld 2-3     0.0   0.1   0.6   2.0   5.7  68.1  97.5  98.8  99.7  100
HPC_Kleinkummerfeld 9-4     0.0   0.1   0.6   2.0  14.5  83.6  95.0  98.0  99.5  100
HPC_Kleinkummerfeld 18-3    0.0   0.1   0.6   2.0  16.1  87.0  97.7  98.6  99.6  100
HPC_Testfeld Lidl WHV       0.5   1.0   2.0   4.5   8.0  13.0  21.0  33.0  63.0  100
```

Check against the three known public scores (same grey-area caveat as section 1): with this candidate as truth, the triple
{Audorfring, Airbus BS12-5bis8, KK 9-4} predicts 66.6 / 40.6 / 47.8 against the observed 62.3 / 39.7 / 47.7. Two triples fit within 5
and 13 within 8; v2 still fits none. So v2's sands plus a till-like Audorfring is a coherent explanation of our scores.

Unaffected by the correction: the ppm verification (ruler, tray), the Audorfring, Lidl and Münster verdicts, and section 1.
