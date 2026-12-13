# PREREG: anti-déjà vu filter (dv10 filter pilot)
Written 2026-12-13 ~16:30 UTC, BEFORE the run and before any measurement. Notebook: dv10_filter_pilot.ipynb (built by build_filter.py).

## Question
If we remove the pages that look most "AI-like" from the 2025 web, then after continued pretraining on the cleaned web:
(a) does the human−ChatGPT gap on HC3/M4 roll back to the web21 level;
(b) does BPB on human text become LOWER (better) than after removing the same share at random.
Without (b) this is just one more AI-text filter (such filters already exist: Russell 2609.40295, Drayson EMNLP 2025 and others).

## Scorers (both computed on the first 256 tokens of a document)
- **ours** (scorer from our method): two Pythia-160M-deduped, identical recipe (6M tokens, SEQ 512, LR 3e-4, cosine).
  M_gpt is tuned on ChatGPT answers (UltraChat 200k, train_sft-00002, NOT the meter calibration files 00000/00001),
  M_21 is tuned on the 2021 web (CC-MAIN-2021-10/004_00030, outside the pools of earlier runs).
  score = NLL/token(M_21) − NLL/token(M_gpt). Higher = "looks like ChatGPT and not like 2021".
- **det** (detector baseline, Binoculars formula 1:1 with the Hans et al. 2024 repo): observer Qwen2.5-1.5B, performer Qwen2.5-1.5B-Instruct
  (a small pair instead of Falcon-7B to save budget). AI-likeness = −Binoculars score.

## Arms (Pythia-410M-deduped, dv7/dv8/dv9 recipe unchanged: 20M tokens, SEQ 1024, MB 8, ACC 4, LR 1e-4, cosine, eval at steps 305/610)
- Pool: the first ~28M tokens of web25 (CC-MAIN-2025-26/004_00010..19, the same start as the earlier web25 arms).
- Topics: TF-IDF (first 2000 characters) → MiniBatchKMeans k=50 (seed 0). Removal is done WITHIN each cluster: 25% of the cluster's tokens are removed.
- `r_s0`, `r_s1`: random 25% (seed = both the selection and the data order). This is "web25 as is, just smaller".
- `f_s0`, `f_s1`: top-25% by ours.
- `d_s0`, `d_s1`: top-25% by det (d_s1 last; it may be skipped if the budget runs short).
- From the remaining ~21M tokens the first 20M after shuffling are used.
- Controls from earlier runs (same code): web21 = 6 runs (dv7 mix000/mix000b s0/s1, dv8 cal000 s0/s1), web25 = dv7 mix100 s0/s1.

## Metrics (step 610)
- G = gap = mean over pairs of BPB(human) − BPB(ChatGPT), HC3 (900 pairs) and M4 (900 pairs).
- H = BPB on human text: main = mean of (HC3 human, M4 human). Additionally: web21-heldout (500 docs from 004_00031)
  and web25-heldout (500 docs from CC-MAIN-2025-26/004_00030, the "cost" of the filter on ordinary modern web).
  CAUTION: web21-heldout may give ours a head start (M_21 is trained on the 2021 web, the filter makes the data "look like 2021"), so it is not the main metric.

## Analysis (fixed in advance)
- Gap rollback: R = (G(r) − G(f)) / (G(r) − G21), where G21 = mean of the 6 earlier web21 runs, G(·) = mean over seeds. Same for R_det.
- ΔH = H(f) − H(r) (below zero = the filter helps human text). Same for ΔH_det.
- CI: bootstrap over texts (10,000) + run-to-run noise. Gap noise: SD of the 6 earlier web21 runs (≈0.003). H noise: SD of H over the 6 earlier web21 runs
  and the spread between seeds in this run, whichever is larger (known in advance: SD of H between runs ≈0.010, so the pilot only detects |ΔH| ≳ 0.02).

## Go/no-go criterion (fixed in advance)
- **GO**: R ≥ 0.5 on HC3 and on M4 AND ΔH < 0 with the 95% CI entirely below 0.
- **"Just a filter"**: R ≥ 0.5 on both, but the ΔH CI touches 0 (no harm, no visible benefit) → weak for a second paper, another argument is needed (e.g. better than a detector).
- **NO-GO**: R < 0.25 on both OR ΔH > 0 with the CI entirely above 0 (the filter hurts human text).
- Otherwise "unclear" (more seeds needed).
- Secondary (ours vs detector): ours is "better than the detector" if R(f) − R(d) ≥ 0.2 or ΔH(f) < ΔH(d) with the CI of the difference below 0.

## Scorer diagnostics (printed before training, do not affect the criterion)
- AUROC and pairwise accuracy on HC3/M4 (how well the scorer works as a detector).
- Shift web21→web25: share of web25 documents above the 75th percentile of web21-heldout (without a shift it would be 25%).
- Spearman ours vs det on the pool, overlap (Jaccard) of the removed sets, length of the removed pages, the 8 most "AI-like" pages per scorer.

## Honest expectations and risks
- dv5/dv9: the 2025 web barely changes human BPB (Δhuman ≈ 0). So a large benefit on (b) is unlikely; the probable outcome is "just a filter".
- ours catches not only AI text but also "new compared to 2021" (fresh topics, words). Topic clusters partly neutralize this.
- One pool, one pair dataset per eval language, 2 seeds: this is a pilot, not a final result.
