# Déjà vu: three applications on existing data (2026-12-10)

Data: per-text BPB on HC3 (900 questions, a human answer + a ChatGPT answer) from dv5 (Pythia-410M, 40M tokens) and dv6 (Pythia-1.4B, 20M tokens). No new GPU runs. Full output: `analysis/applications_first_pass_output.txt`, code `analysis/applications_first_pass.py`.

## 1. Perplexity detector ("low loss = ChatGPT")
The threshold is chosen on the web21 arms: 5% false positives on humans. The same threshold is applied to the other arms.

| model | arm | AUROC | FPR humans | TPR ChatGPT |
|---|---|---|---|---|
| 410M | web21 (a/b) | 0.973 | 5.0% | 88.4% |
| 410M | web25 | 0.978 | 5.3% | 91.0% |
| 410M | synth | 0.985 | 1.6% | 86.8% |
| 1.4B | web21 (a/b) | 0.976 | 5.0% | 90.8% |
| 1.4B | web25 | 0.982 | 4.9% | 93.1% |
| 1.4B | synth | 0.989 | 1.8% | 92.3% |

Conclusion: a detector built on a model that has seen the 2025 web does NOT break; it gets slightly stronger: ChatGPT text is caught better (+2.5 pp TPR at the same FPR). Synth lowers FPR 3× because human text becomes "hard". Caveat: HC3 (late-2022 ChatGPT) is easy, AUROC is ~0.97 anyway. For modern models and short texts the threshold effect may matter more.

## 2. Data audit (gap as an indicator of "AI style" in training)
Shift of the gap relative to the web21 mean: 410M: web25 +0.030, synth +0.180; 1.4B: web25 +0.029, synth +0.154. Noise between two 2021 dumps: ≤0.008. The order web21 < web25 < synth holds in both models. The SHARE of AI text cannot yet be estimated from the gap: that needs a dose-response calibration curve (mixtures). Cost: 410M, 5 mixtures (0/10/25/50/100% synth or web25 in web21) of 20M tokens each ≈ 3 h L4 ≈ 6 CU.

## 3. Evaluation bias (a proxy, not a real LLM judge)
If a "judge" picks the answer with lower loss, the human wins in less than 1% of questions in all arms (saturation: the binary metric does not discriminate). A continuous measure (mean log(BPB_human/BPB_ChatGPT)) grows: 1.4B web21 0.54 → web25 0.60 → synth 0.73 (410M: 0.50 → 0.55 → 0.66). So the bias of a likelihood judge towards the ChatGPT style increases after the 2025 web, and strongly after synthetic data. This is a proxy: a real judge compares quality, not loss.
