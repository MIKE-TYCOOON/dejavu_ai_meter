# Déjà vu dv7: dose-response (mixes of web21 + web25) and the second dataset M4 (2026-12-10)

**Two-line summary.** (1) The effect **replicated on a second dataset**: M4 (gpt-3.5-turbo from spring 2023 on arXiv / WikiHow / Wikipedia, different domains from HC3) gives Δgap +0.020 after 100% 2025 web, HC3 gives +0.022. (2) The gap grows with the share of 2025 web: already **10% gives a signal above noise**, and the curve is **concave**, i.e. the first percent of AI web contribute disproportionately much. Reading the share from a single point more precisely than "0 / a little / a lot" is not yet possible: single-run noise is about ±0.004.

Files: `experiments/dv7_dose_response/dv7_dose_response_results.ipynb` (output, all SCORES), `analysis/dose_response_table.py`, `analysis/dose_response_same_dump.py`, `analysis/dose_response_table_output.txt`. Run: Pythia-410M, 6 points of 20M tokens, L4, 04:55–08:47 UTC, ~10 CU.

## Design
- Each point: continued pretraining of Pythia-410M-deduped with the same LR, seed and batch order. Only the share of **documents** from FineWeb CC-MAIN-2025-26 (2025 web) changes; the rest comes from CC-MAIN-2021-10.
- Points: 0%, **0% from another 2021 dump (CC-MAIN-2021-43)** as the "just another slice of web" noise control; 10%, 25%, 50%, 100%.
- Measurements at 10M and 20M tokens (steps 305 and 610). HC3 900 pairs, M4 900 pairs; the base model was also measured (M4 gap of base = 0.317).
- M4 contamination: share of M4 13-grams in the data ≤0.013% in all three sources. No verbatim leaks.

## Results (end of training, 20M tokens)

Δgap = change of gap(human − ChatGPT) relative to the 0% point (same 2021 dump). Log-ratio = change of the mean log(BPB_human / BPB_ChatGPT). Same idea, but the measure does not depend on the overall loss level.

| share of web25 | HC3 Δgap | HC3 log-ratio | M4 Δgap | M4 log-ratio |
|---|---|---|---|---|
| 0% (other 2021 dump, noise) | +0.0003 | — | −0.0019 | — |
| 10% | +0.0044 | +0.012 | +0.0062 | +0.012 |
| 25% | +0.0123 | +0.015 | +0.0115 | +0.014 |
| 50% | +0.0122 | +0.032 | +0.0133 | +0.030 |
| 100% | **+0.0221** | **+0.046** | **+0.0187** | **+0.037** |

The 95% CI over questions is about ±0.0015 for each point; all points 10–100% are above zero. But the real uncertainty is larger, see the caveats.

**Curve shape.** Fitting through zero, a square root (√share) describes the points 2.7–14× better than a line (SSE) in all four cases: HC3 and M4, steps 305 and 610. At 10% the curve reaches 19–37% of the full effect, at 50% already 55–82%. Put simply, **the model has no "threshold"**: a small admixture of AI text already gives a noticeable part of the effect.

**Comparison with dv5.** dv5 (40M tokens, 100% 2025 web) had +0.022 at 20M tokens; here +0.022. It matches.

## Caveats (honestly)
1. **One seed.** The 25% point looks like an "unlucky run": its whole loss is higher (ChatGPT +0.008, human +0.020 relative to 0%). Because of that its Δgap almost equals the 50% point, and its log-ratio lies below expectation. Run-to-run spread at the level of one point is about ±0.004, larger than the CI over questions. So 25% and 50% cannot be told apart from one point each.
2. **The Δgpt / Δhuman decomposition is unreliable here.** The two 2021 dumps give different overall loss levels (±0.012 for both ChatGPT and human). The robust measure here is the gap or the log-ratio: the overall level cancels out in them.
3. Pythia may have seen the M4 human texts (Wikipedia / arXiv) in The Pile. This is the same for all points, so we only compare Δ.
4. 410M and 20M tokens. There is no curve for 1.4B.

## What this gives the paper
- **The second dataset removes the question "is the effect only on HC3"**: other domains, another ChatGPT version, the same sign and almost the same size.
- **Dose-response:** the larger the share of 2025 web, the larger the gap. This is a strong causal argument. The curve is concave: small shares of AI text already matter.
- For an "audit of the AI-text share" the calibration is still coarse. Refining it needs 2 seeds per point (another ~10 CU) or more tokens per point.

## Update: seed 1 (A100, 16:28–~17:50 UTC, ~12 CU)
Same design, another seed (document and batch order). Δgap relative to the 0% point of the same seed, 20M tokens (`analysis/dose_response_two_seeds.py`, `analysis/dose_response_two_seeds_output.txt`):

| share of web25 | HC3 seed0 / seed1 / mean | M4 seed0 / seed1 / mean |
|---|---|---|
| 0% (other 2021 dump, noise) | +0.0003 / +0.0046 / +0.0024 | −0.0019 / +0.0047 / +0.0014 |
| 10% | +0.0044 / +0.0054 / +0.0049 | +0.0062 / +0.0063 / +0.0063 |
| 25% | +0.0123 / +0.0173 / +0.0148 | +0.0115 / +0.0120 / +0.0117 |
| 50% | +0.0122 / +0.0137 / +0.0130 | +0.0133 / +0.0162 / +0.0148 |
| 100% | +0.0221 / +0.0312 / **+0.0267** | +0.0187 / +0.0239 / **+0.0213** |

- **Replicated on the second seed:** all points 10–100% are positive on both datasets. On M4 the curve is monotone and the square root (√share) fits almost perfectly (SSE 1.5e-6 vs 63e-6 for a line).
- On HC3 the 25% point is again above 50%, with a different seed. So it is not training randomness but probably the specific document sample (both seeds use the same documents).
- The "other 2021 dump" noise reaches 0.005. This is comparable to the 10% effect on HC3; on M4 the 10% effect is slightly above noise. Bottom line: **10% is borderline, 25% and above is clearly visible.**
- **Blind reading of the share** (calibrate the curve on one seed, estimate the points of the other): error up to ~2× (e.g. with a true 100%, estimates of 64–228% on HC3 and 64–152% on M4). So the scale is coarse: it separates "0 / ~10% / ≥25–50%", but not more finely. Precision needs averaging over seeds and more tokens.
