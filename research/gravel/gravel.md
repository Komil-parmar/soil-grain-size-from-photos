# Gravel (>2 mm, >6.3 mm) in the six private sands: full-tray measurement

This took about 50 minutes. Nothing outside `research/gravel/` was touched and nothing was submitted.

## TL;DR

| sand | stone area >2 mm (detected, lower bound) | stone area >6.3 mm (detected) | clod-like lumps >2 mm (rejected) | v14 F(2) / F(6.3) | **estimate F(2) [80 %]** | **estimate F(6.3) [80 %]** | recommendation |
|---|---|---|---|---|---|---|---|
| Airbus BS10-4bis7 | 0.02 % | 0 | 0.18 % | 98.37 / 99.47 | 98.4 [97.5–99.6] | 99.5 [99.0–99.9] | keep v14 |
| Airbus BS12-5bis8 | 0.04 % | 0 | 0.48 % | 97.68 / 99.27 | 97.7 [97.0–99.5] | 99.3 [98.8–99.9] | keep v14 |
| **Kleinkummerfeld 2-2** | **1.07 %** (0.91–1.24 across photos) | **0.30 %** | 0.00 % | 98.72 / 99.48 | **96.5 [94.0–98.0]** | 99.4 [99.0–99.7] | **change F(2) to 96.5** (F(6.3) 99.4, F(20) 99.9) |
| Kleinkummerfeld 2-3 | 0.07 % | 0 (one ~12 mm stone was missed, which adds about 0.16 %) | 0 | 98.38 / 99.41 | 98.4 [97.0–99.3] | 99.4 [99.0–99.8] | keep v14 |
| Kleinkummerfeld 9-4 | 0.12 % | 0 (two ~10 mm stones were missed or cut) | 0 | 97.75 / 99.16 | 97.8 [96.5–99.0] | 99.2 [98.8–99.6] | keep v14 |
| Kleinkummerfeld 18-3 | 0.03 % | 0 | 0.11 % | 98.58 / 99.45 | 98.6 [97.8–99.6] | 99.5 [99.0–99.9] | keep v14 |

The final rows are in `research/gravel/rows.csv`. They are the v14 values except KK 2-2.

**Bottom line**
- **KK 2-2 is the only sand with real, measurable gravel.** It has rounded and angular pebbles: two stones of about 13 mm in photo (2), 0.3 % area above 6.3 mm, and many 2–6 mm grains.
- Detected stone area averages 1.07 % of the tray, which is 25–100× more than any other private sand. The detector misses roughly half to two thirds of the 2–6 mm grains in the coarse band (checked by eye; see the crop below). Correcting for that puts the stone area at about 3–3.5 %, so F(2) is about 96.5.
- **The reviewer's KK 2-2 reading of 10–15 % comes from the coarsest patch.** My per-tenth profile of photo (2) peaks at about 3 % detected, roughly 9 % after the recall correction, in the bottom 30 % of the tray. The other half of the tray is below 0.6 %. The tray average is much lower than any single crop.
- **The reviewer's 2-3 (97.5) and 9-4 (96.3) proposals are not supported.** These trays show only isolated stones: about 0.1 % detected, about 0.3–0.8 % after the recall correction. That is less than the 1.6–2.3 % above 2 mm that v14 already allows, so their F(2) does not need to go down. The remaining >2 mm mass in v14 is the sand's own continuous coarse tail (2–3 mm grains), which no stone detector can separate from the matrix.
- **Airbus BS10, BS12 and 18-3 support the clods finding** (`research/opus3/clods.md`). The visible >2 mm lumps are crumbly, sand-textured aggregates; the detector rejects them on interior texture. Distinct stones cover ≤0.04 % (BS10 has one glittery schist pebble of about 8 mm). v14's 1.4–2.3 % above 2 mm is, if anything, generous. I keep v14 rather than raising F(2), because the coarse sand tail and possible clods with stone cores are not measurable here.

## Method (`detect.py` was the first try; the numbers come from `analyze.py`)
1. **Resolution:** native photo / 2 = 9.76 px/mm, full frame (5712×4284 → 2856×2142), for all 18 private-sand photos.
2. **Tray mask:** smoothed brightness and blue-axis threshold, largest component, eroded 6 mm. It covers about 50 000–55 000 mm² per photo.
   Caveat: in 9-4 and parts of KK 2-2 the mask also cuts away darker, coarse material at the tray edge, which is the segregation band. This biases the measurement low.
3. **Candidates:**
   - (B) Pixels whose sand-grain-scale texture (|DoG σ1–σ2 px|, normalised by brightness) is below 0.55× the local matrix median. These are smooth, glossy stone interiors. Then close 0.4 mm and open 1 mm.
   - (A) Cellpose cpsam masks at 9.76 px/mm (`seg.py`). These were available for the first 12 photos only. For the sands they mostly return the big lumps; on KK 2-2 they return thousands of grain masks.
4. **Stone vs clod:** a stone has median interior relative texture < 0.75, or strong colour/brightness contrast (ΔE > 25 against the 15 mm median background, with texture < 1.0). Everything else ≥2 mm is "clod-like" and goes in the rejected column.
5. **Size:** each object is assigned whole to >2 / >6.3 / >20 mm by its equivalent-ellipse minor axis (≈ intermediate axis for a particle lying flat).
6. **Aggregation:** area fractions per photo are averaged over the soil's photos with equal weights, since tray areas are equal within ±5 %. The per-tenth profiles along the long axis are in `area_frac.csv`, column `prof`.

## Converting to mass, and the uncertainty
- **Train calibration was not feasible in the time available.** The one sand-like training soil with small gravel, H616 (F(2) 98.3), is a brown, clod-rich material photographed at 4.6 px/mm. It does not resemble these trays, and the other low-gravel training soils are silty or clayey with clods.
- **So the conversion is geometric:** mass fraction ≈ area fraction × (0.7–1.5).
  - Surface-area fraction ≈ volume fraction for a thick, randomly pluviated layer.
  - Factors above 1 come from coarse grains that are partly buried. Factors below 1 come from coarse grains that roll to the surface and edges.
- **Detector recall was judged by eye** on 80 mm crops (`ov/chk_kk22_band.jpg`, `ov/chk_four.jpg`):
  - Stones ≥8 mm are caught whole in KK 2-2. In 9-4 and 2-3, however, one ~12 mm dark stone and one ~10 mm white stone were missed or only partly caught.
  - Only about 30–50 % of the 2–6 mm pebbles in the KK 2-2 band are caught.
  - So true area ≈ detected × (2–4) for >2 mm and × (1.2–2) for >6.3 mm.
  - Precision looks high: green objects are real pebbles. Some are 1.5–2 mm.
- **KK 2-2:** 1.07 % × (2–4) × (0.7–1.5), plus about 0.3 % for the excluded edge band, gives 1.8–6.7 % above 2 mm. Centre about 3.5 %, so F(2) is about 96.5 [94–98].
  - Above 6.3 mm: 0.30 % × (1.2–2) × (0.7–1.5) = 0.25–0.9 %, so F(6.3) is about 99.4 [99.0–99.7].
  - No stones above 20 mm were seen, so F(20) stays at 99.9.
- **Other sands:** the corrected stone content is 0.05–0.8 % above 2 mm. The v14 tail, 1.3–2.3 % above 2 mm, is consistent with that once the sand's own continuous tail is included. A log-normal with d50 0.5 mm and σ_ln 0.6 already puts about 1.6 % above 2 mm.
- The detector is a **lower bound**. The real uncertainty is in the recall factor, which was set by eye and not by a labelled count. The 80 % ranges above carry that.

## Side note for whoever applies the change
- Lowering KK 2-2 F(2) from 98.72 to 96.5 moves 2.2 points of mass into the gravel range.
- The finer sieves (0.063–0.63 mm) can be either scaled by 96.5/98.72 = 0.9775 or left as they are. Scaling is the consistent choice: v14's F(0.63) of 77.7 becomes 75.9, and F(0.2) of 12.1 becomes 11.8.
- I did not build that row into a submission.

## Files
- Overlays at 9.76 px/mm, one per photo: `research/gravel/ov/<photo>_ov.jpg`.
  - Colours: green = stone 2–6.3 mm, red = stone 6.3–20 mm, yellow = rejected clod-like lump, blue = tray-mask boundary.
  - Example: `research/gravel/ov/iPhone16_HPC_Kleinkummerfeld 2-2 (2)_ov.jpg`.
- Spot checks: `ov/chk_kk22_band.jpg` (KK 2-2 coarse band, 80 mm) and `ov/chk_four.jpg` (9-4 (2), 9-4, BS12 (2), 2-3 (2)). Raw crops: `ov/crop_kk22_band.jpg`, `ov/crop_bs10.jpg`. Contact sheet: `ov/contact.jpg`.
- Per-photo numbers: `research/gravel/area_frac.csv`. Code: `analyze.py`, `seg.py`, `detect.py` (first attempt, superseded).
- Cellpose masks: `research/gravel/masks/`. 12 of 18 photos were done before the job was stopped; the photos without masks use detector (B) only.
