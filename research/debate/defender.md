# Defender: v13's private sands vs Codex12's 3 %-finer hedge

Nothing was submitted, and no `submission_*.csv`, `src/` or `cache/` file was changed. Work took about 30 minutes.
- Script: [sim_defender.py](sim_defender.py). It is an independent, simplified Monte Carlo, 400k draws per scenario, run with 2 seeds.
- Optional file: [candidate_defender.csv](candidate_defender.csv).

**Verdict: I concede the direction, but not the size.**
- A finer v13 helps the v13 + v9 pair in almost every world I can build.
- The 3 % edit's advantage over a 1.5 % edit (+0.03) is smaller than the spread between models. The 1.5 % edit has the better worst case and about a quarter of the standalone cost.
- **Recommendation:** upload the 1.5 %-finer file if you want an edit; v13 unchanged is a near-tie. Do not go to 3–5 %.

## Model, and a check that the files match the claims

The setup:
- Each private sand gets a lognormal truth curve between v13's F(0.063) and F(2), with F(0.063) noise of ±1 pp.
- log d50 offset = shared + site (Airbus / KK) + local.
- The reported width is shared across sands at 0.235 (narrow) or 0.29 (broad), with ±0.035 shared and ±0.02 per sand.
- Lidl truth lies between the v13 and v9 Lidl rows, plus 3 pp of noise per sieve.
- The v8/v9 public contrast on BS6-3 (0.51 ± 0.05) is applied as an importance weight; the effective sample size is about 2,400.

Checks on the files:
- v9 is ×1.17–1.19 coarser than v13 in d50 on every sand, at the same width (0.23–0.27 vs 0.23–0.27).
- Codex12's file equals my "×0.97 d50" shift to within 0.05 pp. The arithmetic is right.
- v13's sands are almost identical to v8's (within 0.5 pp at 0.2/0.63 mm). The v8/v9 public contrast is therefore a direct test of v13 vs v9 on BS6-3.

## Gain on the 7-soil best-of-two vs v13 + v9 (EMD, positive = better)

| Scenario (log10 SDs: shared / site / local) | 3 % finer (Codex12) | 1.5 % finer | 1.5 % coarser |
|---|---:|---:|---:|
| A: 0.06 / 0.03 / 0.06, narrow (Codex12-like) | **+0.15** | +0.09 | −0.11 |
| B: A, broad 0.29 | +0.08 | +0.05 | −0.07 |
| C: A, no v8/v9 conditioning | +0.17 | +0.09 | −0.11 |
| E: shared 0.03 | +0.08 | +0.05 | −0.08 |
| F: shared 0.015 (Opus7's measured transfer ±) | +0.05 | +0.04 | −0.07 |
| G: 0 / 0 / 0.09 (no cross-soil sharing) | +0.04 | +0.03 | −0.05 |
| H: truth centre +0.008 log (Opus7 centre, coarser than v13) | +0.11 | +0.07 | −0.09 |
| K: centre +0.03 | +0.07 | +0.04 | – |
| M: centre +0.05 | +0.03 | +0.03 | – |
| N: 0 / 0 / 0.09, broad, centre +0.015 | **−0.02** | −0.00 | – |
| O: 0.03 / 0.015 / 0.06, broad, centre +0.008 | **−0.00** | +0.01 | – |
| P: A, very broad 0.33 | +0.05 | +0.03 | – |
| **Equal-weight mean over 16 scenarios** | **+0.082** | **+0.051** | – |
| **Worst scenario** | −0.018 | −0.003 | – |

- The Monte Carlo standard error is 0.004–0.012.
- A 5 % shift beats 3 % only at high centres (+0.076 vs +0.066 at K). It loses in N and O (−0.06 / −0.05).

## Rebuttals to Codex12's assumptions

1. **The 0.06 / 0.03 / 0.06 SDs.**
   - The 0.06 shared SD is a prior, not a measurement. Opus7's only measured transfer term is ×1.012 ± 0.0125 (§1a), about 0.005 log10. The 0.77–0.99 correlations are between estimators on the same soil.
   - At shared 0.015–0.03 the 3 % gain falls from 0.15 to 0.05–0.08.
   - Concession: in my model the gain does *not* vanish without sharing (G: +0.04, not Codex12's −0.001 / +0.005). Even with independent errors, the min over two means keeps a small selection effect. It turns negative only when that is combined with broad widths and a coarser centre (N, O).
2. **The 65 % DIN probability.**
   - In both models, DIN acts like a broader reported width at about the same centre.
   - Broadening (B, P) shrinks the gain to +0.05–0.08 but does not flip its sign. P(DIN) is a second-order lever, not the crux.
3. **Conditioning on the v8/v9 contrast.**
   - It is close to neutral: the posterior mean shared offset is −0.006 to +0.005 log10 (A vs B).
   - Codex12's narrow-and-fine branch is real: T(0.2) is pinned at 20.1 when T(0.63) is clipped above 82.4. The line branch, T(0.2) + T(0.63) ≈ 102.5 against v13's 105.95 for BS6-3, points about 3 % coarser.
   - They roughly cancel, so the conditioning neither creates the gain nor removes it. Dropping it (C) changes the gain by 0.01.
4. **Is v9 on the coarse side in every world?**
   - In d50, yes, on all six sands (×1.17–1.19), and also on Lidl (F(6.3) 33.6 vs 38.5).
   - In width, no. v9 has v13's width, so the pair does not hedge broad worlds at all, and a d50 shift cannot fix that (P: +0.05 at best).
   - The hedge works only along the d50 axis and only on the fine side. Its value is bounded by how far v13's centre sits from the truth's centre; once the centre is coarser by ≥ 0.03 log the gain is ≤ 0.07.
5. **Is 0.09 distinguishable from noise?**
   - It is distinguishable from Monte Carlo noise (se ≈ 0.008).
   - It is not distinguishable from model-structure noise: the same edit spans −0.02 to +0.20 across reasonable scenarios.
   - It is also 1 % of the expected ~8.5. In any single world the realised gain has an SD of 0.40: in scenario A, P(gain) = 47 %, P(loss) = 26 %, and P(no change) = 27 % (v9 wins).
   - It is an expected-value nudge, not a fix.

## What Codex12 gets right
- The best-of-two objective really does reward moving v13 away from v9. The asymmetric partner truncates the coarse tail, and my independent model reproduces this.
- A coarser move is wrong everywhere (−0.05 to −0.11).
- Keep Lidl, F(0.063), the gravel tails and widths as they are. I agree with Codex12, Fable8 and lit.md here. Codex12's width ×1.10, fines-to-2.78 % and BS12 edits each have a sign that depends on the scenario.

## Final position
- **Upload [candidate_defender.csv](candidate_defender.csv):** v13 with the six private sand d50s ×0.985, F(0.063) and F(2) held, Lidl and the public rows unchanged. Pair it with v9.
  - Its expected gain is +0.05 (from −0.003 to +0.11), against +0.08 (from −0.02 to +0.20) for the 3 % edit.
  - Its standalone cost is about a quarter of the 3 % edit's (about 0.6 EMD row distance from v13 vs 1.2).
  - The extra 0.03 EV of the 3 % edit is smaller than the scenario spread, so I take the lower-regret option.
- **The 3 % file is acceptable if you weight Codex12's high-sharing scenario.** The difference between the three choices (v13, 1.5 %, 3 %) is about 0.03–0.08 expected EMD and is dominated by the ~8.5 floor.
- **Rows of the 1.5 % file:**

| Row | F(0.2) / F(0.63), % |
|---|---|
| BS10 | 16.9610 / 86.3670 |
| BS12 | 24.8304 / 88.9475 |
| KK2-2 | 12.0573 / 77.6803 |
| KK2-3 | 5.2763 / 62.5244 |
| KK9-4 | 16.4694 / 78.2147 |
| KK18-3 | 20.5677 / 83.7835 |
