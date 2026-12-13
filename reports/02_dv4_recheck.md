# Déjà vu, step 2: re-check + exposure DiD (dv4), 2026-12-09

> Part of the early, noisy pilot on existing pretrained models (correlational design).

Notebook: `experiments/dv1_4_pilot_pretrained_models/dv4_recheck_and_hc3_did.ipynb`, L4, ~2.5 hours, ~17 CU.
Files: `dv4_part_a_code.csv`, `dv4_part_b_hc3.csv`, `dv4_scores.json` (all BPB), `analyze_dv4.py` (in `experiments/dv1_4_pilot_pretrained_models/`).

**BPB** (bits per byte) = how many bits the model needs per byte of text. The lower, the more "familiar" the text is to the model.
**gap** = BPB(human) − BPB(AI). Above 0 means AI text is easier for the model than human text.

## Short version

1. **Part A (code).** Recomputing in fp32 with batch=1 matches the pilot (correlation 0.998–1.0). So it is not a measurement bug. But there is no time trend: Qwen3.5 (Feb 2026) has the same gap as 2024 models. A gap around 0 appears only for SmolLM3 and Granite 4.x, and these models are weaker on code in general, even on old 2019–2021 code. Spearman gap~date ρ = −0.14, p = 0.72.
2. **Part B (HC3 texts: ChatGPT Dec 2022 vs humans, same questions).** For 2024+ models ChatGPT answers are relatively easier than for pre-2023 models. This is the déjà vu direction.
   - Relative gap: 0.54 → 0.66. **All 9 POST models are above all 5 PRE models** (permutation p = 0.0005).
   - Absolute gap: 0.369 → 0.406 (permutation p = 0.055). Controlling for overall model strength (log BPB): +0.069, p = 0.001.
   - A pair of equal strength: Pythia-2.8B (2023, BPB 0.619) and Qwen1.5-1.8B (2024, BPB 0.605). Gap 0.367 vs 0.414.
3. **Main caveat.** The effect comes almost entirely from the **Qwen family**. Without Qwen (SmolLM2, Granite 3.1, OLMo-2 vs PRE) the absolute gap does not grow: 0.357 vs 0.369, p = 0.86. The largest gap is Qwen3.5-2B (0.474).

## Part B table (human − chatgpt, BPB)

| model | date | overall BPB | gap | rel. gap |
|---|---|---|---|---|
| gpt2-xl | 2019-11 | 0.694 | 0.362 | 0.516 |
| gpt-neo-1.3B | 2021-03 | 0.674 | 0.381 | 0.549 |
| opt-1.3b | 2022-05 | 0.686 | 0.360 | 0.511 |
| pythia-1.4b | 2023-02 | 0.653 | 0.377 | 0.558 |
| pythia-2.8b | 2023-02 | 0.619 | 0.367 | 0.571 |
| Qwen1.5-1.8B | 2024-02 | 0.605 | 0.414 | 0.666 |
| Qwen2-1.5B | 2024-06 | 0.567 | 0.404 | 0.685 |
| Qwen2.5-1.5B | 2024-09 | 0.533 | 0.389 | 0.695 |
| SmolLM2-1.7B | 2024-10 | 0.528 | 0.364 | 0.622 |
| granite-3.1-2b | 2024-12 | 0.507 | 0.367 | 0.671 |
| OLMo-2-1B | 2025-04 | 0.551 | 0.341 | 0.586 |
| Qwen3-1.7B | 2025-04 | 0.538 | 0.403 | 0.722 |
| SmolLM3-3B | 2025-06 | 0.891 | 0.503 | 0.582 |
| Qwen3.5-2B | 2026-02 | 0.621 | 0.474 | 0.751 |

## Part A table (code, fp32, batch=1)

| model | date | human BPB | gap (mean over repos) | median gap |
|---|---|---|---|---|
| granite-3.1-2b | 2024-12 | 0.731 | −0.025 | −0.061 |
| Qwen3-1.7B | 2025-04 | 0.688 | −0.023 | −0.061 |
| SmolLM3-3B | 2025-06 | 1.139 | +0.050 | −0.005 |
| granite-4.0-1b | 2025-10 | 1.001 | +0.054 | +0.005 |
| Olmo-3-7B | 2025-10 | 0.765 | −0.012 | −0.050 |
| Qwen3.5-4B | 2026-02 | 0.725 | −0.012 | −0.036 |
| Qwen3.5-0.8B | 2026-02 | 0.820 | −0.026 | −0.071 |
| Qwen3.5-2B | 2026-02 | 0.747 | −0.025 | −0.070 |
| granite-4.1-3b | 2026-04 | 0.961 | +0.016 | −0.024 |

## What it means

- The simple version "all new models get used to AI text over time" is **not supported** by our data: no trend on code, and on text the effect rests on one family.
- But there is a **concrete and interesting signal**. Qwen is known for training on a lot of synthetic data (texts written by other LLMs). Models that "ate" more LLM text find ChatGPT text noticeably easier. So déjà vu may come not from calendar time (web contamination) but from **the share of synthetic data in training**. This is a narrower and more testable hypothesis.
- Comparing different models with each other runs into the fact that models differ in everything at once: data, architecture, strength. A clean answer needs an experiment where only one thing changes.

## Next step (proposal): controlled continued pretraining

Take one small base model (e.g. Qwen3-0.6B-Base or SmolLM2-360M). Make several copies and continue pretraining each on the same amount of data (e.g. 50–100M tokens), changing only the source:
1. FineWeb, a 2021 dump (web before ChatGPT);
2. FineWeb, a 2025 dump (web with AI text);
3. synthetic data (e.g. Cosmopedia, texts from an LLM);
4. control: no continued pretraining.

Then measure the gap on HC3 and on our code. If copies 2 and 3 shift the gap towards AI more than copy 1, this is **causal** evidence of déjà vu, i.e. "what the model saw is what it finds easy". Estimated cost: 30–60 CU on A100 or L4.
