# Coarse soils rebuilt from scratch (fable6)

Scope: Audorfring, Muenster, Lidl. CPU only, no GPU. Nothing in `src/`, `cache/` or any submission CSV was touched; nothing was submitted.
Scripts and images are in `research/fable6/` (`loso.py`, `phys.py`, `mass.py`, `mont.py`, `img/`). Rows are in `coarse_rows.csv`.

## Verdict

**I found no evidence that any v7 coarse row is wrong by tens of EMD.** My independent rows land 3–8 EMD from v7 on each soil.
The large remaining risk is not removable from the photos: Audorfring could still be 35 (finer till) or 60 (hidden gravel) EMD off.
Gemini's round-6 rows for Muenster and Lidl are contradicted by the photos; its Audorfring row is a real alternative (30 %).

| Soil | My best row (0.002 … 63 mm) | EMD to v7 | P(best) | Main alternatives |
|---|---|---|---|---|
| Audorfring | 7 / 13 / 25 / 44 / 64 / 80 / 88.5 / 93 / 96 / 100 | 8.2 | 0.50 | finer till, fines 54 (0.30); gravelly, F(2) 65 (0.12) |
| Muenster | 0 / 0 / 0 / 1.5 / 2.5 / 4 / 7.5 / 12.5 / 27 / 83 | 4.0 | 0.55 | finer, F(20) 36, F(63) 90 (0.25); coarser, F(20) 19, F(63) 75 (0.17) |
| Lidl | 0.5 / 1.2 / 2.7 / 6 / 9.5 / 15 / 23.5 / 35 / 65 / 100 | 3.1 | 0.55 | finer, F(20) 73 (0.25); coarser, F(20) 55 (0.20) |

The Audorfring and Muenster probabilities do not sum to 1; the remainder is "something else" (for Muenster that includes Gemini's row, about 3 %).

## 1. How well do train analogues work? (`loso.py`, `phys.py`, `mass.py`)

- **Nearest train analogue, leave-one-soil-out, cached segmentation + texture features:** mean EMD 41–48 (median 25–32); the median-curve baseline is 83.
  - It works only inside the H18x/H36x/H615 crushed-gravel family (4–23 EMD), because those are near-replicates of each other.
  - It fails on the mixed soils: H037 41, H038 41–80, H637 119–188, H516 149–188.
- **None of the three test soils has a real analogue.** In feature space Audorfring is 4–5× the typical nearest-neighbour distance from any train soil, Lidl 6–30×, Muenster further still.
  - By lump coverage Audorfring matches H367/H181 (gravels, F(2) 30–37); by texture it matches H037/H405/H549 (fines 28–76). That is the clod-vs-stone question, and features cannot settle it.
- **Median of the nine "crumbly" train soils** (H405, H668, H126, H549, H617, H030, H037, H038, G190) as an Audorfring predictor: 5 / 11 / 24 / 50 / 76 / 94 / 95 / 99 / 100 / 100.
  Leave-one-out inside that group: mean 54, median 38 (H037 105, H038 146). So about 30–40 EMD is the honest error scale for Audorfring from analogues.
- **Does the surface show too many coarse stones (Gemini's "armouring")? Train says no, the opposite.**
  - Share of the >2 mm material retained on 20 mm, area-weighted from segmentation vs lab, for the nine gravel soils: 5.7 / 10 / 14.5 / 8.4 / 5.6 / 8.9 / 10 / 27 / 4.0 vs lab 7 / 6 / 20.5 / 20.5 / 19 / 19 / 16 / 33 / 11.6. The photo under-reads the lab in 7 of 9.
  - Weighting by area × minor axis (one-layer mass) is about unbiased: 15 / 23 / 32 / 22 / 15 / 19 / 20 / 53 / 9.5.
  - A mass model that adds a 10 mm bed of hidden fines is too fine on train by 2–7 points at F(20) and 15–25 points at F(6.3).
  - H374 has a block over 100 mm in the photo and the lab reports 7.4 % above 63 mm. So this lab does keep cobbles in the curve (63 mm is not capped at 100).

## 2. Audorfring: till with clods, not a gravel

- At native resolution (`img/aud1_nat.jpg`, `img/aud3_matrix.jpg`) nearly every lump has a matte, pimply surface of cemented sand grains, the same colour as the matrix. These are oven-dried clods.
  The matrix itself is crumbs of 0.5–3 mm; there is no loose clean sand and no dust.
- Real stones are few and obvious: smooth, rounded, lighter. The same egg-shaped pebble (about 45 × 30 mm) and a white quartz pebble reappear in photos 1, 2, 3 and 5, so the photos are the same sample re-poured.
  - Rough mass count: pebbles over 20 mm are about 90 g in a 1.5–2.5 kg sample, so F(20) ≈ 95–96. Adding the smaller true stones gives F(6.3) ≈ 93 and F(2) ≈ 88.
- Caution from train: H374 looks cloddy at contact-sheet scale but is weathered rock (F(2) 29). At full resolution its lumps show fresh grey fracture faces. Audorfring's lumps do not.
- Fines: the photos cannot measure them. The clod surfaces are sandy, which argues against a clay-rich soil (70 % fines). A North German boulder marl prior gives 35–45; the crumbly-train median gives 50; Gemini says 54.
  I put the best row at 44, slightly above v7's 40, because two of three independent priors are finer.
- Below 0.063 mm: train soils with this much fines always have a hydrometer branch. Train clay share is low (F(0.002)/F(0.063) median 0.09), but those are different soils; a till should carry more. I use 0.16.
- **Answer: till/clods. v7's F(0.063) ≈ 40 and F(2) ≈ 89 are sound; if anything move fines up a little.** P(genuinely gravelly, F(2) < 75) ≈ 12 %.

## 3. Muenster: F(20) ≈ 27, F(63) ≈ 83

- The same six big stones (yellow block, round brown cobble, purple, flint with white cortex, pink granite, dark grey) are in all five photos. The whole sample is in view and was re-poured each time.
- The tray floor is visible between stones at the left edge of photos 1 and 4, with only a sprinkle of coarse sand on it (`img/mun4_left.jpg`). The stones are clean.
  So the layer is about one stone deep, there is no hidden sand bed, and fines are near 1 %. This rules out Gemini's F(2) 24 / F(20) 72.
- Scale check: the HPC ruler in photo 5 reads about 14.4 px/mm against the listed 13.94; it lies on top of the stones. Scale is right to about 3 %.
- F(20): area-weighted gives 32, one-layer mass-weighted gives 16; train says the truth lies between, nearer the mass-weighted side. Central 27 (v7: 28).
- F(63) is a discrete question about two stones:
  - Yellow block, about 103 × 80 mm, about 560–640 g: retained on a 63 mm square mesh unless it is thinner than about 41 mm (P ≈ 0.8).
  - Round brown cobble, about 75 × 64 mm, about 325 g: borderline, probably passes (P retained ≈ 0.3).
  - Sample mass is about 3–6 kg. So F(63) ≈ 83 if only the yellow block is retained, ≈ 75 if both, 100 if neither. Median 83 (v7: 79.4).
- Below 0.063 mm: sieve-only zeros, as for every train soil under 5 % fines except two borderline cases.

## 4. Lidl: 0/45 crushed-rock base, F(6.3) ≈ 35, F(20) ≈ 65

- Stones reach about 40 × 50 mm with intermediate axes of 30–40 mm, and nothing has a minor axis over 40 mm. That is a 0/45 grading, not Gemini's 0/32.
- Coverage by stones over 20 mm is 0.21. Train soils with F(20) of 85–91 have 0.02–0.05, and H374 with 0.13 has 76.5. Extrapolating gives F(20) ≈ 67. Gemini's 82 would need coverage near 0.05.
- Coverage over 6.3 mm is 0.65 (train maximum 0.40 at F(6.3) 51–57), which extrapolates to F(6.3) ≈ 30. Coverage over 2 mm is 0.79, like H615/H368/H374 (F(2) 23–29).
- A Fuller curve for 0/45 gives 3.7 / 6.7 / 12 / 21 / 37 / 67 at 0.063 … 20 mm, which agrees with the photo estimates.
- Fines: every stone is dust-coated and there are segregated dust heaps on the right of photos 1 and 2. I use 6 %.
- Below 0.063 mm: borderline. Train soils at 4.3–5.0 % fines split 2 : 2 between zeros and small hydrometer values; at 6 % I keep small values. Cost of being wrong is about 2 EMD.

## 5. What this means for the "~65 EMD still missing on public" question

- The coarse rows are probably not where a tens-of-EMD error sits, unless Audorfring is public and is one of its two alternatives.
- If one submission is to test a coarse hypothesis holistically, the only one with real probability mass and large effect is Audorfring finer (fines ≈ 54; my alt_finer row is 32 EMD from v7).
  I would not submit Gemini's Muenster or Lidl rows: the photos contradict them and they would cost about 60 and 26 EMD if my rows are right.

## Limits

- No new segmentation was run; coverage numbers come from the cached Cellpose particles, which miss part of each occluded stone.
- Stone dimensions, sample mass and the 63 mm retention call are my own readings from the photos, good to about ±10 %; stone thickness is not visible at all.
- Probabilities are judgement, not calibrated.
- I do not know whether the test curves come from the same lab as train. If the lab differs, the sub-0.063 mm conventions could differ too.
