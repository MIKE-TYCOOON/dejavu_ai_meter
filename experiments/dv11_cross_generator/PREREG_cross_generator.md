# Pre-registration: cross-generator test of the AI-meter (dv11)

Written 2026-12-14, ~02:00 UTC, BEFORE the run and before any measurement.

## Why

Reviewer concern: the meter is calibrated and blind-tested only on gpt-3.5 answers (UltraChat). The blind points
2/5/15/20% come from the same source as the calibration, so that test is in-distribution. We do not know what the meter
reports if the AI text on the web comes from a different model. This experiment tests that directly.

## Other generator

Llama-3-70B-Instruct: Magpie-Align/Magpie-Pro-300K-Filtered (Xu et al. 2024, arXiv 2406.08464), open, no gating.
Only model answers are used (`from == 'gpt'` in `conversations`), length > 200 characters (as for UltraChat).
Training documents: shard `train-00000-of-00003`, rows shuffled with Random(1234), taken from the start until the token budget is reached.
Properties to keep in mind when interpreting: answers are long (the "300K longest" filter) and use a lot of markdown (`**`, lists).
This is a different model family, a different SFT and a different style. Cosmopedia is NOT used (it works through a different
mechanism: a shift on the human side).

## Design (dv8 recipe unchanged)

Pythia-410M-deduped, 20M tokens, SEQ 1024, MB 8, ACC 4, LR 1e-4, warmup 100, cosine, evaluation at step 610.
web21 = the same CC-MAIN-2021-10 shards 004_00010..19 and the same first documents (taken in order) as in the dv8 seeds 0, 1, 2.
Mixing by tokens, whole documents, shuffled with Random(SEED_MIX).
Branches (seed = SEED = SEED_MIX):

- `xl05_s0`, `xl15_s0`: 5% and 15% Llama + web21, seed 0
- `xl05_s2`, `xl15_s2`: the same, seed 2
- `cal000_s0`, `cal000_s2`: the base M_ref (100% web21) repeated in this run, seeds 0 and 2

Why seeds 0 and 2 and not 1: for seed 1 the meter's reference run cal000 is an outlier (gap 0.3749 vs 0.3680 for the
dose-response mix000 of the same seed; for seed 0 it is 0.3696 / 0.3693). Seeds 0 and 2 have a consistent base.
Why repeat cal000: the Llama mixes and the old base are computed in different sessions (different GPU, bf16 non-determinism).
A fresh base in the same run removes this noise and also checks that the old base is reproducible.

Evaluation: HC3 900 pairs, code, M4 900 pairs (as before, same indices), plus a tail appended to EVAL:
300 held-out Llama answers (shard train-00002) and 300 held-out UltraChat gpt-3.5 answers (train_sft-00002), cut to 1500 characters.
The tail is a manipulation check: it confirms that the model actually learned the Llama text (BPB on Llama goes down).

## Analysis

Δ = gap(branch) − gap(base of the same seed), gap = BPB(human) − BPB(ChatGPT) over pairs, mean of HC3 and M4
(as in `analyze_three_seeds_binoculars.py`).
Calibration curve: mean of the three dv8 seeds (0, 1, 2), points 1/3/10/30%, inverted on the sqrt axis.
Estimated share = invert(mean Δ over seeds 0 and 2). 80% and 95% intervals: bootstrap over pairs + σ = 0.003 per run
(as in the paper), and additionally with the pooled σ = 0.0035.
PRIMARY base: the fresh cal000 from this run. Secondary: the old cal000 from dv8 (seeds 0 and 2).
Main measure: the ratio k = estimate / true share, for 5% and 15%, and the overall k over the two mixes (mean).

## Criteria (fixed in advance)

1. Manipulation check: BPB on held-out Llama drops more in xl15 than in xl05, and in both more than in cal000.
   If not, the test is not informative (the model did not learn the Llama text).
2. "Transfers": both true shares (5%, 15%) inside the 80% interval and the overall k in [0.7, 1.3].
3. "Underestimates": overall k < 0.7 and for 15% the upper end of the 80% interval < 15%. Then the meter measures a
   "gpt-3.5 equivalent": text of other models counts with weight k. This is not a failure but a property of the method:
   the 2025 estimate of 12.4% becomes a lower bound, consistent with Pangram (Russell, arXiv 2609.40295, a detector
   trained on many generators) reporting 16.1%. In the paper: k as a correction range and an explicit caveat.
4. "Overestimates": overall k > 1.3 and for 15% the lower end of the 80% interval > 15%. Then the Llama style (markdown,
   long answers) shifts the gap more than gpt-3.5, and web estimates may be too high if the web has a lot of such text.
5. Otherwise: "inconclusive" (noise, k between zones); report as is.

Additionally (not a criterion): Δ separately on HC3 and on M4; Δ BPB on held-out UltraChat (transfer from Llama to the gpt-3.5 style).

## Budget

6 branches × ~12.7 min on A100 ≈ 80 min + data loading ≈ 1.5 h, ~18–20 compute units. On L4 about 2.5× longer.
