# fable8 red-team of `submission_v13_local.csv` (private rows: 6 sands + Lidl)

Nothing was submitted. No `submission_*.csv`, `src/`, `cache/` or `ext/` file was touched or run. About 45 minutes.

## Verdict
**I found no evidence-backed reason to expect a 3+ EMD error in any private row that a change would fix.**
The remaining risk is the known one (sand d50 ×1.2 and sorting, about 7–9 EMD per sand), and the v13 + v9 pair already
hedges its largest part. Two small optional edits are listed below; together they are worth about 0.1–0.2 on the 7-soil mean.

## Issues, ranked by expected EMD

| # | Row(s) | Finding | Expected effect | Change |
|---|---|---|---|---|
| 1 | Lidl, 0.2 and 0.63 mm | Sand-range shape is finer than every reference | about 1 EMD on Lidl (0.15 on the mean) | optional: F(0.2) 10 → 9, F(0.63) 16 → 14.5 |
| 2 | BS12 (and BS10), 0.63 mm | Blend moves against the only score-backed sorting evidence | ±1 EMD on BS12, sign depends on sorting | optional: BS12 F(0.63) 88.51 → 86.57 (v11's value) |
| 3 | Pair | Neither v13 nor v9 covers very broad sands (reported width ≈ 0.33) | known, 7–9 EMD per sand in that world | no change possible with one upload |
| 4 | Everything else checked | see "No change" list | – | **no change** |

### 1. Lidl sand-range shape (optional, about 1 EMD on one soil)
- v13 has F(0.2)/F(2) = 0.40 and F(0.63)/F(2) = 0.64.
- The nine train gravels with F(2) < 40 give 0.21–0.45 (median 0.365) and 0.45–0.62 (median 0.57). v13's 0.63 mm ratio is
  above all nine.
- A Fuller curve gives 0.32 and 0.56 for any top size.
- Fable7's own row was 9 / 14.5. The extra +1 / +1.5 came from the Gemini text prior, which argued for finer F(2) and F(20),
  not for a different sand-range shape.
- With F(2) kept at 25, the train-median shape gives 9.1 / 14.3. Suggested: **F(0.2) = 9, F(0.63) = 14.5**; everything else unchanged.
- The rest of the row stands:
  - F(2) 25 / F(6.3) 38.5 / F(20) 70 sits between Fuller 0/32 (25 / 44 / 79) and Fuller 0/45 (21 / 37 / 67), and above the
    photo measurement (22.5 / 32 / 65, `research/opus4/coarse.md`). The low F(6.3) relative to F(2) and F(20) matches the
    measurement and the visibly bimodal material (paste plus 20–45 mm stones), so I would not raise it.
  - v9's Lidl row is 9.1 EMD away on the coarse side, so the pair hedges this soil well.
  - 0 / 0.2 / 1.0 below 0.063 mm: train soils with ~5 % fines split 2 : 2 between zeros (H181, H183) and hydrometer values
    (H368, H615). The small non-zero values cost 0.6 EMD at most under zeros. No change.
  - F(63) = 100: the largest stones I measured in photos 1 and 3 are about 37 × 43 mm. No change.

### 2. Airbus sands at 0.63 mm (optional, a coin flip weighted by one piece of evidence)
- Reported log10 widths implied by the rows (probit between F(0.063) and F(2)):
  - v13 private sands: BS10 0.225, BS12 0.24, KK2-3 0.23, KK2-2 0.25, KK18-3 0.26, KK9-4 0.27.
  - v9: about 0.23. H616 (train): 0.20. Fable7's score-fitted BS6-3 (25.3 / 77.2): **0.33**.
- BS6-3 is the same site and presumably the same lab as BS10 and BS12. Its fitted F(0.63) was 6.4 below v11.
- The blend nevertheless raises F(0.63) against v11 for BS12 (+1.9) and KK9-4 (+1.2), following Opus7's narrow widths.
  Opus7 states it did not score a world where all widths are about 0.28.
- Reverting BS12 F(0.63) to v11's 86.57 gains 0.97 EMD if BS12 is as broad as BS6-3 and loses 0.97 if Opus7 is right.
  I lean slightly to the revert because of the same-site evidence, but the BS6-3 width comes from a nine-score fit, not from
  the exact v8/v9 equation. Leaving it is defensible. Codex11 scored v13 equal to v11 in its broad scenario (9.46).

### 3. What the pair does not cover
- v9 is v13-like in width and ×1.15–1.2 coarser in d50; the sand rows are 6.2–7.2 EMD apart, all in one direction.
- "All sands much finer" is excluded by the v8/v9 public contrast. "All sands as broad as BS6-3" is covered by neither file
  (about 8–9 EMD per sand for v13 there, about 7 for v9). One upload cannot fix that without giving up the centre.

## No change (checked, nothing found)
- **Arithmetic and IDs.** All 7 sand rows equal 0.5 × v11 + 0.5 × `opus7/sand_rows.csv` to 1e-4 at every sieve. The Lidl row
  matches 0/0.2/1.0/5.5/10/16/25/38.5/70/100. IDs and column order match `sample_submission.csv`. All rows are monotone,
  within 0–100, and 100 at 200 mm. Audorfring and Münster equal v11. v13b's private rows are identical to v13's.
- **Zeros below 0.063 mm for the sands.** All four low-fines sieve-only train soils (H181, H183, H516, H616) report zeros,
  and H616 is the only clean train sand. Correct.
- **Sand F(0.063) of 1.9–4.3.** H616 has 2.8, H516 0.8, and the BS6-3 fit 2.9. Worst case about 1 EMD.
- **Sand gravel tails (F(2) 97.7–98.7, F(6.3) 99.2–99.5, F(20) 99.8–99.9).**
  - I hand-counted pebbles > 2 mm on the full KK9-4 photo (2), the most pebbly sand: about 90 pebbles of 2–5 mm plus one
    17 × 13 mm stone on 246 × 184 mm, about 2 % of the area. v13 has 2.25 %.
  - KK2-2 and KK2-3 show isolated 2–3 mm grains only. Train sands give 97.6–99.8 at 2 mm.
- **Sand sizes against the photos.** Native 12 mm crops at 50 px/mm: typical grain widths are about 0.6–0.8 mm for KK2-3,
  0.4–0.5 for KK2-2 and KK9-4, 0.3–0.5 for KK18-3, 0.3–0.4 for BS10 and 0.25–0.35 for BS12.
  - The order and levels agree with v13 (d50 0.31–0.55). By eye KK2-3 looks nearer v9 (F(0.63) 51) than v13 (61), but surface
    views favour coarse grains, and v9 covers that side.
  - The pixel scale was verified earlier against the ruler and tray (`research/fable2/redteam.md`); EXIF confirms the
    iPhone 16 main camera at 48 MP.
- **Per-sieve averaging of v11 and Opus7.** It is a convex combination of two monotone curves, so it stays monotone and
  scores no worse than the average of the two. The resulting widths (0.23–0.27) sit between H616 and the BS6-3 fit.

## Method limits
- My automatic pebble detector (low-texture blobs) missed most pebbles, so the KK9-4 gravel figure is a hand count on one photo.
- Grain sizes from the crops are visual estimates, good to perhaps ±25 %.
- The Fuller and train-shape references for Lidl are priors, not measurements.
