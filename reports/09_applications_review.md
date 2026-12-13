# Déjà vu: three applications, a critical review and additions (2026-12-10)

This continues `08_applications.md`. There were no new GPU runs: everything is computed on existing per-text BPB (BPB, bits per byte, i.e. loss normalized by the text length in bytes) from the notebooks `dv5_continued_pretrain_results.ipynb` (Pythia-410M, 40M tokens) and `dv6a_base_web21a_web21b_results.ipynb` + `dv6b_web25_synth_results.ipynb` (Pythia-1.4B, 20M tokens). The data cover all five arms of both models.

Code and raw outputs are in `analysis/`: `common.py` (loading), `detector_eval.py` / `corpus_audit.py` / `preference_bias.py` and their `*_output.txt`. The code reads directly from the notebooks in `experiments/`, so it can be rerun. The earlier `applications_first_pass.py` reads from the same notebooks.

**Short version.** The numbers of the first report are correct and were reproduced. But three of its conclusions are weaker or stronger than they should be:
1. Detector: in the strict-threshold regime (FPR 1%) the web25 effect is **4× larger** than in the first report (+9…+12 pp TPR, not +2.5).
2. Audit: the phrase "the gap orders the arms by the share of ChatGPT text" is inaccurate. For synth the gap grows for a different reason, and intervals over questions understate the real uncertainty.
3. Bias: there is a binary test that does not saturate. On "tie" pairs the model after web25 picks ChatGPT in 66–82% of cases vs ~50% in the control.

---

## 1. Perplexity detector ("low loss = ChatGPT")

**What we do.** A BPB threshold is chosen on the web21 arms so that it falsely fires (FPR, false positive rate) on 5% or 1% of human answers. Then the same threshold is applied to the other arms. TPR (true positive rate) = share of ChatGPT answers the detector catches. Δ = difference from web21, 95% CI from a paired bootstrap over 900 questions.

| model | FPR threshold | arm | FPR humans | TPR ChatGPT | ΔTPR vs web21 | ΔFPR vs web21 |
|---|---|---|---|---|---|---|
| 410M | 5% | web21 a/b | 5.2 / 4.8 | 87.4 / 89.3 | — | — |
| 410M | 5% | web25 | 5.3 | 91.0 | **+2.6 [+1.6, +3.7]** | +0.3 [−0.3, +1.1] |
| 410M | 5% | synth | **1.6** | 86.8 | −1.6 [−2.8, −0.4] | **−3.4 [−4.6, −2.3]** |
| 410M | 1% | web25 | 1.1 | 68.6 | **+9.4 [+7.7, +11.3]** | +0.1 [−0.2, +0.5] |
| 410M | 1% | synth | 0.8 | 60.0 | +0.9 [−1.3, +2.9] | −0.2 |
| 1.4B | 5% | web25 | 4.9 | 93.1 | **+2.3 [+1.4, +3.4]** | −0.1 [−0.8, +0.6] |
| 1.4B | 5% | synth | **1.8** | 92.3 | +1.6 [+0.6, +2.7] | **−3.2 [−4.4, −2.2]** |
| 1.4B | 1% | web25 | 1.0 | 68.6 | **+11.8 [+9.9, +13.9]** | +0.1 [−0.2, +0.3] |
| 1.4B | 1% | synth | 0.6 | 69.3 | +12.6 [+10.3, +15.0] | −0.4 |

**Conclusions:**
- **web25:** the detector falsely accuses humans as often as before (ΔFPR ≈ 0, the interval includes 0), while catching ChatGPT better. The stricter the threshold, the larger the gain: at FPR 1% it is +9…+12 pp. This makes sense: a strict threshold catches only the "easiest" texts, and web25 makes ChatGPT texts easier exactly near that boundary. For detectors the low-FPR regime matters most, so this is the main number of application 1.
- **synth (checked separately on purpose):** with the old threshold the FPR on humans drops from 5% to 1.6–1.8%, about 3×. But this is a **calibration failure, not an improvement**: humans became "hard" for the model, so the old threshold became too cautious. For 410M the TPR even fell (−1.6 pp, the interval excludes 0). If the threshold is recalibrated on the synth model itself, it becomes the best detector (TPR 95–97% at FPR 5%). Practical takeaway: **a threshold chosen on one model version must not be transferred to another** without recalibration.
- **The same failure exists even for base.** The web21 threshold on the original model gives FPR 6.4–7.1% instead of 5%. So any continued pretraining shifts the calibration. That is why the paper compares with web21, not with base, which is what we do.
- **By HC3 source:** the whole AUROC gain comes from open_qa (0.957 → 0.963 → 0.975) and wiki_csai. On reddit_eli5 AUROC is already 0.996 with no room to grow (ceiling effect).

**New: a detector from the difference of two checkpoints.** Take score = log(BPB_web21 / BPB_web25) for each text, i.e. how much the text "got lighter" after the 2025 web. This is a direct test of déjà vu at the level of a single text.
- AUROC 0.89 (410M) and 0.92 (1.4B). The control web21a vs web21b gives 0.58–0.61.
- The ChatGPT answer's loss fell more than the human answer's to the same question in **90% (410M) and 93% (1.4B)** of questions.
- Honest caveat: the control is not 0.5, so "just another slice of web" gives a little signal too. But 0.9 vs 0.6 is a large margin.

As a practical detector this is not useful because it needs two models. But it is a strong **illustration** for the paper: the effect is not just an average, it is present in almost every pair.

## 2. Data audit

**The order of the arms is confirmed**: Δgap vs the web21 mean for 410M: web25 +0.030, synth +0.180; for 1.4B: +0.029 and +0.154.

**Critique of the first report:**
1. **"Ordered by the share of ChatGPT text" cannot be claimed.** Synth consists of Mixtral texts, not ChatGPT. Its huge gap comes almost entirely from human text becoming harder (Δhuman +0.13…+0.18), while ChatGPT texts barely got easier (for 410M Δgpt is only −0.004). Looking only at the "ChatGPT got easier" component (Δgpt), the order for 410M is different: web25 (−0.024) is stronger than synth (−0.004). The correct formulation: **AI data in training leave two fingerprints of different nature.** Δgpt shows habituation to the style (déjà vu), Δhuman shows estrangement from human text. An audit has to look at both numbers, not at one gap.
2. **The share cannot be estimated from the gap, and this is directly visible.** A naive estimate "web25 = X% synth" gives incompatible answers: for 410M 17% by gap, 594% by Δgpt and 4% by Δhuman; for 1.4B 19% / 90% / 4%. So synth cannot serve as a "100% anchor". A calibration on mixtures of one and the same source (dose-response) is needed.
3. **Intervals over questions understate the uncertainty.** Two 2021 arms (simply different slices of web) differ by 0.008 for 1.4B. With 50 questions this noise is already "significant" by p-value in 72% of subsamples, with 100 questions in 95%. So the real noise measure is the spread between data slices (and between seeds), not a bootstrap over questions. Good news: the web25 effect (+0.029) is about **4× this noise level** (≤0.008) at all checkpoints. The paper should say exactly that: "the effect ≈ 4× the spread between two 2021 slices", not only "the CI excludes 0".

**Pros for an audit:**
- **The signal is cheap.** To tell web25 from web21a, 10 questions are enough: significant in 85% of subsamples for 410M and 97% for 1.4B. The caveat of point 3 still applies: "tell apart" means "above the noise level", not just p < 0.05.
- **The signal appears fast and plateaus.** Δgpt for web25 is already −0.016…−0.022 at the first checkpoint (5–10M tokens) and barely grows afterwards (−0.024). So the gap reacts to the mere **presence** of the style faster than to its amount. It is therefore unknown in advance whether the dose-response curve is linear. This is exactly the open question the dose-response experiment answers.

**Dose-response: cost (not run here, needs a decision).** Pythia-410M, 20M tokens per mixture. The 0% and 100% points already exist: web21a and web25 at step 610 from dv5. Three new web21+web25 mixtures are needed: 25/50/75%. Time: ~33 min of training plus ~10 min of measurement per mixture, ≈ 2.5 h L4 ≈ **6–8 CU** (at dv5's actual rate ≈ 3 CU/h). With three more web21+synth mixtures (10/25/50%) ≈ 12–15 CU. Better to run after the second seed, to know the seed noise.

## 3. Evaluation bias (a proxy, not a real LLM judge)

**What is wrong with the binary metric of the first report.** When comparing answers to **the same** question, the ChatGPT answer has lower loss in >99% of cases in any arm. The metric is saturated and does not discriminate. Confirmed.

**A continuous measure with intervals.** Bias = mean log(BPB_human / BPB_ChatGPT), difference from the web21 mean:

| | 410M | 1.4B |
|---|---|---|
| web21 a/b | 0.494 / 0.501 | 0.535 / 0.545 |
| web25 | 0.545, Δ **+0.048 [+0.045, +0.050]** | 0.596, Δ **+0.057 [+0.054, +0.059]** |
| synth | 0.664, Δ +0.167 | 0.729, Δ +0.189 |
| base | 0.527, Δ +0.030 | 0.577, Δ +0.037 |

An interesting detail: the original model (base) "likes" ChatGPT more than the models continued-pretrained on the 2021 web. Continued pretraining on the old web removes some of this bias, and the 2025 web brings it back with interest.

**New: a binary test on "ties" that does not saturate.** Take pairs "human answer to question i" and "ChatGPT answer to a different question j" that a reference model considers equally hard (BPB difference < 0.01). Matching is one-to-one, without repeats. Then see which one another model picks, i.e. which has lower loss. Without an effect we expect ~50%.

| reference for the "tie" → who picks | 410M | 1.4B |
|---|---|---|
| control: web21a → web21b | 52% ± 8 | 57% ± 9 |
| web21a → web25 | **77% ± 7** | **82% ± 7** |
| web21b → web25 | **70% ± 8** | **77% ± 7** |
| web21a → synth | 93% ± 4 | 96% ± 4 |
| (reference base) web21a / web21b / web25 / synth | 56 / 47 / **68** / 85 % | 43 / 46 / **76** / 93 % |

(n = 114–137 pairs; ± is the 95% interval from the binomial approximation.)

**How to read it.** Among pairs where the model trained on the 2021 web "could not choose", the model trained on the 2025 web picks the ChatGPT style in 70–82% of cases. This is an understandable, non-saturating metric of the preference shift.

**Caveats:**
- This is a **likelihood preference** ("which text is more familiar to the model"), not a quality judgment. The answers in a pair are to **different** questions, so the test measures style, not which answer is better. A real LLM judge looks at quality. The literature on self-preference links likelihood to judge decisions, but we did not test that link here.
- The 1.4B control gives 57%, so small deviations from 50% also arise from plain data noise. The web25 effect is still 20+ pp higher.

## How to present it in the paper

1. **The main result** stays causal: continued pretraining on the 2025 web makes ChatGPT text easier (Δgpt ≈ −0.024 in both models) and barely touches human text.
2. **A "Consequences" section**, three short, modest points:
   - *Detection:* for a perplexity detector on a model trained on the fresh web, ChatGPT text is easier to catch, especially at low FPR (+9…+12 pp). Separately: transferring a threshold between model versions breaks the calibration (synth: FPR 5% → 1.7%).
   - *Data audit:* two fingerprints (Δgpt and Δhuman) distinguish "habituation to the AI style" from "estrangement from humans". The signal is visible on ~10 questions, but the AI share cannot be estimated without a calibration on mixtures.
   - *Likelihood preference:* on "tie" pairs the share of ChatGPT picks grows from ~50% to 70–82%. Present this as motivation for testing real LLM judges, not as a result about judges.
3. **Uncertainty** should be computed over data slices and seeds, not only over questions. Wording for the text: "the effect ≈ 4× the noise between two 2021 dumps".
4. What is still missing for a strong version: a second seed, dose-response (6–8 CU), texts from modern models instead of 2022 ChatGPT.
