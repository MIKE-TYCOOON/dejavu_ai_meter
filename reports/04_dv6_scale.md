# Déjà vu dv6: scale to Pythia-1.4B (2026-12-10)

Design as in dv5 (410M), but Pythia-1.4B-deduped, 4 arms × 20M tokens, L4, AdamW8bit, LR 2e-4/3. Two parts: dv6a (base, web21a, web21b) and dv6b (web25, synth), same data and seed.
Contamination: share of HC3 13-grams in the data ≤0.06% in all arms; web25 is not dirtier than 2021.

| arm | HC3 human BPB | HC3 ChatGPT BPB | gap (h−gpt) |
|---|---|---|---|
| base | 0.8525 | 0.4727 | +0.380 |
| web21a | 0.8708 | 0.5027 | +0.368 |
| web21b | 0.8761 | 0.5004 | +0.376 |
| web25 | 0.8790 | 0.4778 | +0.401 |
| synth | 1.0016 | 0.4753 | +0.526 |

Compared with the mean of the two 2021 arms (paired bootstrap over 900 questions, 95% CI):
- noise web21a−web21b: −0.008 [−0.009, −0.006]
- web25: Δgap +0.029 [+0.028, +0.031]; ChatGPT −0.024 [−0.025, −0.023]; human +0.006 [+0.004, +0.007]
- synth: Δgap +0.154 [+0.149, +0.159]; ChatGPT −0.026; human +0.128 [+0.123, +0.133]

Compared with 410M (dv5): web25 Δgap +0.030 (ChatGPT −0.024, human ~0) → 1.4B reproduces it almost 1:1. synth: human +0.176 at 410M, +0.128 at 1.4B (estrangement from human text is a bit weaker in the larger model, but ChatGPT also gets easier here, −0.026).
Code: the human−AI gap on code is the same in all arms (no effect), as in dv5.
Cost ≈ 7 h L4 ≈ 14–15 CU. Files (in `experiments/dv6_scale_1_4b/`): dv6a_base_web21a_web21b_results.ipynb, dv6b_web25_synth_results.ipynb, dv6c_seed1_results.ipynb, analyze_dv6.py, dv6_summary.csv.

## Second seed (dv6c, 2026-12-10, A100)
Seed 1 + other shards of the same datasets (004_00020-29 / train-00020-29), arms web21a_s1, web25_s1, synth_s1, 20M tokens.

| arm | human | ChatGPT | gap |
|---|---|---|---|
| web21a_s1 | 0.8687 | 0.5002 | +0.3685 |
| web25_s1 | 0.8784 | 0.4755 | +0.4029 |
| synth_s1 | 0.9913 | 0.4787 | +0.5126 |

- web21a seed1 vs seed0: +0.0004 [−0.0012, +0.0019] (seed and shards add almost no noise)
- web25_s1 vs web21a_s1: Δgap +0.034 [0.033, 0.036]; ChatGPT −0.025; human +0.010
- synth_s1 vs web21a_s1: Δgap +0.144 [0.139, 0.149]; human +0.123; ChatGPT −0.021
- Against the mean of the three web21 arms: web25 seed0 +0.030, seed1 +0.032; synth +0.156 / +0.142.
Conclusion: both effects replicate on the second seed and on other slices of data.
