# dv11 cross-generator test of the AI-meter: result (2026-12-14)

Output: `dv11_cross_generator_results.ipynb` (L4, 6 branches × 37 min, all finished, no errors).
Analysis: `python analyze_cross_generator.py dv11_cross_generator_results.ipynb` → `analyze_cross_generator_output.txt`.
Pre-registration: `PREREG_cross_generator.md`.
Generator: Llama-3-70B-Instruct (Magpie-Pro-300K-Filtered), mixed into web21 by tokens, Pythia-410M, 20M tokens, seeds 0 and 2.

## Manipulation check: passed

BPB on 300 held-out Llama answers vs the fresh base: 5% mix −0.099, 15% mix −0.145 (both seeds in the same direction).
Side effect: BPB on held-out UltraChat (gpt-3.5) answers also drops, −0.039 / −0.062. Llama text also makes the ChatGPT style more familiar.

## Meter (ChatGPT calibration curve, mean of 3 seeds)

| Llama mix | base | Δgap | estimate [80%] | k = estimate / true | symmetric factor max(k, 1/k) | per seed (0 / 2) |
|---|---|---|---|---|---|---|
| 5% | fresh (primary) | +0.0198 | 8.8% [5.2, 12.9] | 1.77 | 1.77 | 7.7 / 10.1 |
| 15% | fresh (primary) | +0.0248 | 13.3% [9.3, 17.6] | 0.89 | 1.13 | 10.9 / 15.9 |
| 5% | old | +0.0175 | 6.8% [4.2, 10.1] | 1.35 | 1.35 | 8.1 / 5.5 |
| 15% | old | +0.0224 | 11.2% [8.2, 14.3] | 0.75 | 1.33 | 11.3 / 11.1 |

95% intervals (σ 0.0035), fresh base: 5% [2.7, 16.3], 15% [6.2, 21.9]; both true shares are inside.
Symmetric error factor over the two mixes (fresh base): **geometric mean 1.41**, arithmetic mean 1.45.
Base reproducibility: seed 0 fresh 0.3701 vs old 0.3696 (+0.0005); seed 2 0.3644 vs 0.3695 (−0.0051).

## Verdict by the pre-registration: INCONCLUSIVE

The 15% mix is inside its 80% interval; the 5% mix is just below the lower end (5.0 vs 5.2). None of "transfers",
"underestimates" or "overestimates" is strictly met.

Note on the summary metric. The pre-registration defined the overall k as the mean of the raw ratios,
(1.77 + 0.89) / 2 = 1.33. This metric is misleading: over-estimation at 5% and under-estimation at 15% partly cancel.
We therefore report the two mixes separately and the symmetric error factor max(k, 1/k): 1.77 (5%) and 1.13 (15%),
geometric mean 1.41. The verdict does not change (the 5% point is already just outside its 80% interval).

## What it means

- The déjà vu effect is not specific to ChatGPT: text from another model family shifts the gap in the same direction
  and by a similar amount. The meter sees it with an error within ~1.8× (5% → 8.8%, 15% → 13.3%).
- The dose-response for Llama is flatter: from 5% to 15% Δgap grows by +0.005, while the ChatGPT calibration predicts ~+0.009.
  So the meter over-estimates small shares and under-estimates large ones, and a single correction factor cannot describe it.
- Web estimates (2024: 9.0%, 2025: 12.4%) should be read as a "ChatGPT-3.5 equivalent" share; for text from other
  generators the error is of the order of 0.75–1.8×.
- Base noise: the difference between the fresh and the old base for seed 2 (0.005) is of the same order as the
  difference between the 5% and 15% mixes, so conclusions about the shape of the curve are preliminary (2 seeds).

Comparison with the in-distribution blind test (UltraChat, `experiments/dv8_ai_meter/analyze_three_seeds_binoculars_output.txt`):
5% → 6.0% [3.7, 8.4], 15% → 17.5% [14.1, 20.7]. At 15% the Llama estimate (13.3%) is closer to the truth than the UltraChat one.
