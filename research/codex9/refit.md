# Eight-score refit and final two submissions

**Upload [candidate_complement.csv](candidate_complement.csv) next and [candidate_private_median.csv](candidate_private_median.csv) after it.** With both eligible and the eight known scores, select [candidate_complement.csv](candidate_complement.csv) + [candidate_private_median.csv](candidate_private_median.csv). Its modeled expected private EMD is **13.16**, with a central 80% range of 9.04–17.73. The best pair among the eight already scored is [submission_v8_balanced.csv](../../submission_v8_balanced.csv) + [submission_v9_coarser_sand.csv](../../submission_v9_coarser_sand.csv) at 13.63. The wider matching kernel also ranks the recommended pair first, at 12.95.

## Final pair rule

For every eligible pair, compute each CSV’s mean EMD across the seven private soils in each posterior world. Take the lower of those two means within the world, then average across worlds. Select the pair with the lowest posterior mean. The eight scored files enter every comparison. Add each new file once uploaded and condition on its score when it arrives.

Use the first command when both uploads are eligible and scores are pending. Replace the example values in the second command with actual scores. With only the first upload scored, pass its score alone and read `with_one_more_upload` to compare the remaining options. If only one slot gets used and its score is pending, the modeled pair is [submission_v8_balanced.csv](../../submission_v8_balanced.csv) + [candidate_complement.csv](candidate_complement.csv) at 13.29.

```powershell
python -B research/codex9/decision.py --uploaded complement private_median
python -B research/codex9/decision.py --scores complement=19.364 private_median=18.748
```

| Full candidate | Standalone private EMD | Best pair after adding only this file |
|---|---:|---|
| [candidate_posterior_median.csv](candidate_posterior_median.csv) | 14.57 | [submission_v8_balanced.csv](../../submission_v8_balanced.csv) + [submission_v9_coarser_sand.csv](../../submission_v9_coarser_sand.csv) (13.63) |
| [candidate_complement.csv](candidate_complement.csv) | 17.11 | [submission_v8_balanced.csv](../../submission_v8_balanced.csv) + [candidate_complement.csv](candidate_complement.csv) (13.29) |
| [candidate_private_median.csv](candidate_private_median.csv) | 14.21 | [submission_v8_balanced.csv](../../submission_v8_balanced.csv) + [submission_v9_coarser_sand.csv](../../submission_v9_coarser_sand.csv) (13.63) |

The posterior median contains the 11 marginal per-sieve medians for all ten soils. I optimized the complement with that median fixed, weighting each sieve by private status and by the worlds where the complement beats the median. The third file uses the per-sieve median conditional on each soil being private and carries the marginal median for Audorfring. The two conditional medians play different roles in the final pair. All three CSVs passed the exact template, ID order, finite range, monotonicity and 200 mm endpoint checks. [All pair rankings and CSV hashes](decisions.json)

## What the score changes establish

- **Fine till worsened by 8.302 EMD per public soil**, or 24.906 summed. Only the coarse rows changed. Their distances from balanced were 30.849 for Audorfring, 11.506 for Münster and 8.092 for Lidl. Münster and Lidl could account for at most 19.598 together. This forces Audorfring to be public even at the rounding limits. At least one sand is public, so Audorfring contributed at least 13.37 EMD of deterioration. If two sands are public, it accounts for all 24.906 within rounding. The refit puts Audorfring below v7 in signed log-sieve passing area in 94.0% of worlds.
- **Coarser sand worsened by 0.173 EMD per public soil**, or 0.519 summed, despite a 7.28–8.18 EMD change per sand. With one public sand, v8 and v9 nearly tie on that soil. With two, their gains and losses can cancel. The shared sand size multiplier has median 1.01× and a central 80% range of 0.83–1.21×. The central transfer regime still has the most weight.

## Public inclusion and posterior medians

The three leading triples are **BS6-3 / Audorfring / Münster** (50.8%), **Audorfring / BS12 / KK9-4** (35.5%), **BS6-3 / Audorfring / BS12** (3.7%). The main fit gives two public sands 47.0% probability, with a sensitivity range of 36.8%–76.3%.

| Soil | P(public) | Sensitivity range | 0.063 mm | 0.2 mm | 0.63 mm | 2 mm | 20 mm | 63 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BS6-3 | 55.2% | 29.0%–64.9% | 3.4 | 25.9 | 78.9 | 98.0 | 99.8 | 100.0 |
| Audorfring | 100% | 100% | 31.5 | 53.3 | 72.1 | 85.2 | 97.4 | 100.0 |
| Münster | 50.8% | 23.7%–59.2% | 0.3 | 1.1 | 2.7 | 7.4 | 30.5 | 78.0 |
| BS10 | 3.5% | 2.0%–13.3% | 3.5 | 17.2 | 86.1 | 98.3 | 99.9 | 100.0 |
| BS12 | 46.3% | 36.3%–74.9% | 3.8 | 15.8 | 82.8 | 97.6 | 99.9 | 100.0 |
| KK2-2 | <0.1% | <0.1%–<0.1% | 1.8 | 12.7 | 77.2 | 98.6 | 99.9 | 100.0 |
| KK2-3 | <0.1% | <0.1%–<0.1% | 1.8 | 5.8 | 63.8 | 98.3 | 99.9 | 100.0 |
| KK9-4 | 36.2% | 25.5%–52.3% | 2.2 | 24.9 | 84.6 | 97.8 | 99.8 | 100.0 |
| KK18-3 | 5.8% | 4.8%–10.8% | 2.1 | 21.3 | 82.3 | 98.5 | 99.9 | 100.0 |
| Lidl | 2.1% | <0.1%–6.4% | 4.4 | 7.7 | 12.3 | 21.6 | 64.3 | 100.0 |

Passings are percentages. The sensitivity column varies the physical prior and matching width. All 11 sieves are in the [candidate_posterior_median.csv](candidate_posterior_median.csv).

| Hypothesis | Posterior weights | Conditional on that soil being public |
|---|---|---|
| Audorfring | ordinary till 63.3%, finer till 15.7%, hidden gravel 19.0%, gravel rich 2.0% | ordinary till 63.3%, finer till 15.7%, hidden gravel 19.0%, gravel rich 2.0% |
| Münster | area 42.3%, matrix rich 36.2%, cobble rich 21.5% | area 34.4%, matrix rich 42.6%, cobble rich 23.1% |
| Lidl | area 50.9%, broad base course 31.3%, thin matrix 17.8% | area 18.5%, broad base course 73.1%, thin matrix 8.4% |
| Shared sand size | finer 15.5%, central 65.8%, coarser 18.6% | — |
| Sand lab reporting | sieve only 82.8%, hydrometer 10.6%, mixed 6.5% | — |
| Sand sorting | narrow 30.4%, standard 51.6%, broad 18.0% | — |
| Sand fines mass | ordinary 92.0%, elevated 8.0% | — |

## Fit and limits

I started with uniform odds over public triples and used all eight artifact-specific scores with rounding intervals of ±0.005. Triangle bounds leave 19 triples. The monotone convex relaxation leaves 18. The prior mixture gives equal initial weight to the Codex 8 photo and lab model and a wider model with more buried gravel and dispersion at Audorfring, heavier cobbles or more matrix at Münster, and thinner or fuller matrix at Lidl. The refit weights the expanded prior at 73.3%.

Each prior used 1,500,000 draws. I matched the sand-only and coarse-only contrasts separately, then joined them on the other four contrasts using 420,000 pair draws per triple. I redrew private-site variation given the matched shared physical parameters. The main matching width is 0.65×, with 0.50× and 1.00× checks. The ±0.005 intervals govern feasibility. The posterior weights use a smoothed likelihood to estimate the sparse matching probabilities.

Local monotone solves reproduced all eight scores within ±0.005 for 3 of 9 checked triples, covering 54.6% of the smoothed mass. A witness for the leading triple needed less than 0.8 percentage points of adjustment at any sieve. Exact local feasibility for the 35.5% BS12/KK9-4 alternative remains unresolved. This makes the split probabilities model-sensitive. [Refit diagnostics](factor_fit.json) · [Rounded-score checks](geometry.json)

Replay with `python -B research/codex9/factor.py --draws 1500000 --pairs 420000 --keep 1300`, then run `python -B research/codex9/decision.py` and `python -B research/codex9/geometry.py`.
