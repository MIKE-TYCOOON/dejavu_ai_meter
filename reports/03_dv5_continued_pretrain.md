# Déjà vu, step 3: controlled continued pretraining (dv5), 2026-12-09

**One-line summary:** the same model, after continued pretraining on the 2025 web, finds ChatGPT text **noticeably easier** than after continued pretraining on the 2021 web. Human text stays just as hard for it. This is the first **causal** confirmation of déjà vu in this project.

Files (in `experiments/dv5_continued_pretraining_410m/`): `dv5_curves.png` (plot), `dv5_summary.csv` (all numbers), `analyze_dv5.py` (analysis), `dv5_continued_pretrain_results.ipynb` (notebook with outputs, all BPB in the SCORES lines).
Cost: ~13.6 CU (L4, ~4.5 hours).

## Design

- **Model:** Pythia-410M-deduped. Trained on The Pile, which is pre-2021 data, so it has not seen AI text.
- **4 arms.** Each arm starts from the same weights and is continued-pretrained on 40M tokens with the same hyperparameters (LR 1e-4, cosine, 32k tokens per step) and one seed. Only the text source changes:
  - `web21a`: FineWeb CC-MAIN-2021-10 (before ChatGPT);
  - `web21b`: FineWeb CC-MAIN-2021-43 (also before ChatGPT). This is the **noise control**: it shows how much the result changes if we just take another slice of the web;
  - `web25`: FineWeb CC-MAIN-2025-26 (June 2025, the web already contains a lot of AI text);
  - `synth`: Cosmopedia web_samples_v2 (texts written entirely by the LLM Mixtral).
- **Measurements:** BPB after each quarter of training (10, 20, 30 and 40M tokens).
  - HC3: 900 questions, each with a human answer and a ChatGPT answer from December 2022.
  - Our code: 1590 snippets.
- **Gap** = BPB(human) − BPB(ChatGPT). The larger the gap, the more "familiar" ChatGPT text is to the model relative to human text.

## Results (HC3, end of training, 40M tokens)

| arm | human BPB | ChatGPT BPB | gap | gap minus 2021 mean |
|---|---|---|---|---|
| base (no continued pretraining) | 0.959 | 0.560 | 0.399 | — |
| web21a | 0.987 | 0.595 | 0.391 | −0.001 |
| web21b | 0.980 | 0.587 | 0.393 | +0.001 |
| **web25** | 0.990 | **0.568** | **0.422** | **+0.030** |
| synth | **1.159** | 0.587 | **0.572** | **+0.180** |

Paired differences with a bootstrap over HC3 questions, 95% interval:
- web21b − web21a: +0.001 [−0.001, +0.003]. **Noise is almost zero.**
- web25 − web21a: **+0.030 [+0.028, +0.033]**.
- web25 − web21b: **+0.029 [+0.027, +0.031]**.
- synth − web21: +0.180 [+0.172, +0.189].

The web25 effect appears already after the first 10M tokens (+0.019) and holds at all 4 measurements: +0.020, +0.025, +0.030, +0.030 relative to web21a. The noise between the two 2021 slices is at most 0.0065 at every step.

## Where the gap comes from: a two-part decomposition

Compared with the averaged 2021 arms:
- **web25:** human text +0.006 (almost unchanged), **ChatGPT −0.024**, i.e. it got easier. About 80% of the effect comes from the model **getting used to ChatGPT**. This is déjà vu.
- **synth:** **human text +0.176** (much harder), ChatGPT −0.004 (almost unchanged). The huge gap here comes from a different mechanism: the model **gets estranged from human text** because the synthetic data are monotonous. The model did not get much used to the ChatGPT style from Mixtral's synthetic data.

So "AI data in training" produces two different effects, and they can be told apart:
1. **Déjà vu (habituation):** AI text gets easier. The real 2025 web produces it.
2. **Estrangement from human text:** human text gets harder. Pure synthetic data produce it.

## Code

There is no effect on code: web25 − web21 = +0.004 [−0.001, +0.010], synth ≈ 0. Most likely FineWeb contains almost no code, and continued pretraining on web text makes the model worse on code in general (BPB rose from 0.97 to ~1.18 in all arms). Testing déjà vu on code needs continued pretraining on GitHub code from 2021 vs 2025.

## Caveats (honestly)

- One seed and one model size (410M). Data noise is measured (two 2021 arms), seed noise not yet.
- The 2025 web differs from the 2021 web not only in AI text but also in topics and in how people themselves write. People may also have started writing "like ChatGPT". For déjà vu this is still the "data became AI-like" effect, but the mechanism needs refining.
- Not yet checked whether FineWeb 2025 contains verbatim copies of HC3 answers (contamination). This needs an n-gram search.
- HC3 is ChatGPT from December 2022. For completeness, texts from recent models (GPT-4o, Claude, Llama) should be added.

## Next steps (by strength of argument)

1. **Repeat with 2–3 seeds** and check HC3 contamination in FineWeb 2025. About 15 CU, after which the result is defensible.
2. **Dose-response:** mixes of 2021 and 2025 in proportions 0/25/50/75/100%. If the gap grows smoothly with the 2025 share, this is a very strong picture for the paper.
3. **Scale:** Pythia-1B or 1.4B. Check whether the effect grows with model size.
4. **AI-text detector:** filter AI-looking texts out of the 2025 web and retrain. If the effect disappears, it is caused by AI text in the web and not by topics.
5. **Code:** the same on GitHub code (The Stack pre-2021 vs fresh repositories).
