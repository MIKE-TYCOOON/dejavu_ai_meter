---
type: results
date: 2026-12-08
topic: Déjà vu pilot on code: results and next steps
---
# Déjà vu pilot: summary

> Early, noisy pilot. It compares existing pretrained models from different years (a correlational design). Its weak and confounded signal is what motivated the causal continued-pretraining design used from dv5 on.

## What was done
- **Data** (all commits from Nov 10 – Dec 7 2026, i.e. after the cutoff of all models, so the models have certainly not seen them):
  - AI code: 667 snippets from 246 public repositories, commits signed `Co-Authored-By: Claude`.
  - Human code: 347 snippets from 90 of the same repositories, same period, no AI signs in the commit message.
  - Old 2019–2021 code: 576 snippets from 40 well-known repositories (control).
- **Models:** 13 open base models of 1–3B, from Pythia (2020 data) to Granite 4.1 (Apr 2026). Qwen3.5-2B ran out of memory (huge vocabulary) and had to be rerun with a smaller batch.
- **Metric:** BPB (bits per byte: how many bits the model spends per byte of text; lower = the text is more predictable for the model). Does not depend on the tokenizer.
- **gap = BPB(human) − BPB(AI).** If déjà vu exists, the gap should grow in newer models (AI code becomes "more familiar").

## Result (honestly)
1. **2023 – April 2025 (10 models): no effect.** The gap is flat, about −0.065 bits/byte (median) for all models: AI code is slightly *harder* for the model than human code. No slope across generations.
2. **June 2025 – 2026 (3 models: SmolLM3, Granite 4.0, Granite 4.1): the gap jumps to ~0** (AI code becomes as easy as human code). The direction is exactly what déjà vu predicts. Formally the trend is significant (Spearman ρ=0.79, p=0.001; pooled ai×year p≈0.01).
3. **But it is too early to believe it.** The same 3 models behave strangely overall: their overall BPB is worse than that of older and smaller models (e.g. Granite 4.0-1B 0.90 vs Qwen3-1.7B 0.61), and the tails of the distribution are longer. This looks like a measurement artifact (padding, bf16, BOS token, hybrid architectures) or a quirk of these particular families, not déjà vu. And it is only 3 points from 2 families.
4. Why AI code is "harder" overall: it has more comments (10% of lines vs 8%), and comments (natural language) are more expensive than code. Without comments the gap is about 0 for old models.

**One-sentence conclusion:** no effect in models up to spring 2025; in the three newest models a signal in the right direction appears, but it coincides with suspicious behaviour of these models and needs checking.

## What to check first (cheap, ~1–2 CU)
1. Rerun the 3 new models + Qwen3.5 without padding (batch=1) and in fp32, plus a sanity text (known code), to rule out an artifact.
2. Add more 2025–2026 models (Qwen3.5 0.8B/2B/4B, OLMo-3 7B, Granite 4.0-h, Gemma 4 if available). Right now the whole "new era" rests on 3 points.

## Alternative ways to test déjà vu (if the pilot does not hold up)
1. **Exposure DiD (before/after exposure).** Main idea: the déjà vu effect should appear once AI text of a given era *enters* training. Take AI text dated T (e.g. GPT-3.5/GPT-4 era answers from 2023) and human text of the same date. Compare models with a cutoff before T and after T. This is a difference-in-differences: how much more AI text got cheaper than human text for the models that "saw" it. In our pilot all text is fresh, i.e. no model has seen it, so we only measured "getting used to the style", not direct recognition.
2. **Checkpoints of one model.** SmolLM2 and OLMo-2 publish intermediate checkpoints. Track how the gap changes during the training of one model: family, tokenizer and architecture stay fixed, only the data changes.
3. **Scale.** Use 7–9B models (Qwen2.5-7B → Qwen3-8B → Qwen3.5-9B). Small models may not manage to "learn the style".
4. **Token level.** Look at loss separately on comments, variable names, docstrings: the AI "handwriting" shows there rather than in the syntax.
5. **Text instead of code.** Hofmann's déjà vu is about text in general. AI prose (e.g. 2025–26 arXiv abstracts with AI markers, AI-rewritten texts) may give a stronger effect.

## Files (in `experiments/dv1_4_pilot_pretrained_models/`)
- Notebooks: `dv1_collect_code_snippets.ipynb`, `dv1_pilot_collect_and_score.ipynb`, `dv2_score_model_ladder.ipynb`, `dv3_score_model_ladder_embedded_data.ipynb`.
- Data: `code_snippets.jsonl`; BPB per snippet and model: `pilot_scores.json`; table: `pilot_gap_by_model.csv`; plot: `pilot_gap.png`.
