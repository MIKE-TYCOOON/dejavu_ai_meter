# PREREG: genre control for déjà vu (dv9 genre control)
Written 2026-12-13 ~13:50 UTC, BEFORE the run and before any measurement.

## The reviewer's question
web25 (CC-MAIN-2025-26) makes ChatGPT texts "easier" for the model (the human−ChatGPT gap grows by ~+0.025 bits/byte).
Maybe the cause is not AI authorship but genre/topic: the 2025 web has more tutorials, explanatory articles, etc.?

## Design
- Genre labels: WebOrganizer (Wettig et al. 2025, arXiv 2502.10341), two gte-base classifiers:
  FormatClassifier (24 formats: Tutorial, Knowledge Article, ...) and TopicClassifier (24 topics).
  Input `url\n\ntext`, truncated to 512 tokens, argmax label. Each page = one cell (topic × format), 576 cells.
- Pools: web21 = CC-MAIN-2021-10 (same shards as dv7/dv8), web25 = CC-MAIN-2025-26 (same shards as dv7 mix100), ~60M tokens each (3× what is needed).
  Target distribution of each year = share of TOKENS per cell in the first 20M tokens of the pool (exactly the data of the earlier web21/web25 arms).
- Arms (Pythia-410M-deduped, dv7/dv8 recipe unchanged: 20M tokens, SEQ 1024, MB 8, ACC 4, LR 1e-4, cosine, eval at steps 305/610):
  - `rw21_s0`, `rw21_s1`: web21 pages resampled so that the cell mix = that of web25 (main arm).
  - `rw25_s0`, `rw25_s1`: reverse check: web25 pages resampled to the web21 mix.
  - seed = both the training data order and the random choice of pages within cells.
- Page selection: token quota per cell = target share × 20M; within a cell pages are taken in random order; if a cell runs out in the pool, the shortfall is distributed to the other cells proportionally. The TV distance (total variation) of the mix before/after is printed for format, topic and cells, plus the shortfall share.
- Controls come from earlier runs (same recipe, same eval code):
  web21 = dv7 mix000 s0/s1, dv7 mix000b s0/s1, dv8 cal000 s0/s1 (6 runs); web25 = dv7 mix100 s0/s1 (2 runs).
- Metric: gap = mean over pairs of BPB(human) − BPB(ChatGPT), on HC3 (900 pairs) and M4 (900 pairs), step 610.

## Analysis (fixed in advance)
E = G(web25) − G(web21) (means over runs). For the reweighted arms (mean over 2 seeds):
- genre share R21 = (G(rw21) − G(web21)) / E: how much of the web25 effect the genre mix alone produces;
- retention R25 = (G(rw25) − G(web21)) / E: how much of the effect web25 keeps with the 2021 mix.
CI: bootstrap over text pairs (10,000), plus the run-to-run spread of the control (SD of the 6 web21 runs) added to the error.
Computed for HC3 and M4 separately.

## Criterion (fixed in advance)
- "The effect is NOT about genre" (supports déjà vu): R21 ≤ 0.33 AND R25 ≥ 0.67 on both datasets.
- "The effect is mostly genre": R21 ≥ 0.67 OR R25 ≤ 0.33 on both.
- Otherwise "partial": the paper honestly reports the genre share (R21) with its CI.
Reweighting quality check: TV for format and topic after selection ≤ 0.03, otherwise the result is marked as an incomplete control.

## Caveats
- The WebOrganizer classifiers were trained on Llama 3.1 annotations and may assign AI text in the 2025 web to "Tutorial/Knowledge Article". That is fine: the control asks exactly "what if 2021 had the same genre mix".
- Genre is not everything (page length, style within a genre). Mean page length is printed for all arms.
- Controls come from earlier runs (a different Colab session); the earlier run-to-run spread of web21 is SD ≈ 0.003.
