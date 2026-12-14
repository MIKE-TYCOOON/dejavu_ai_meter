# Déjà vu and the AI-meter: summary of all results (11 December 2026)

This file is self-contained: the idea, the design, all key numbers with intervals, novelty and preprint status.

> Later results (3rd seed of the meter, comparison with the Binoculars detector, genre control) are in `experiments/dv8_ai_meter/RESULT_seed2_binoculars.md` and `experiments/dv9_genre_control/RESULT_genre.md`, and in the README.

---

## TL;DR (5 points)

1. **The déjà vu effect on real LLMs.** If a language model is continued-pretrained on the 2025 web (which already contains a lot of ChatGPT text) rather than the 2021 web, ChatGPT text becomes noticeably "easier" for it, while human text barely changes. Δgap = **+0.029…+0.034** with noise **≤0.008**.
2. **Replicates wherever we checked:** 2 model sizes (Pythia-410M and 1.4B), 2 seeds, 2 independent datasets (HC3 and M4).
3. **Dose-response:** the larger the share of 2025 web in training, the stronger the effect. The curve is **concave**, i.e. the first percent of AI text contribute disproportionately much.
4. **AI-meter (main contribution).** The effect is turned into a tool: briefly continue-pretrain a small model on a corpus, and estimate the share of ChatGPT-like text in that corpus from the gap shift, **without a detector and without labels**. Blind test on 4 hidden shares (2/5/15/20%): all 4 true shares fall inside the 80% intervals of the estimate.
5. **Common Crawl by year** (meter estimate): 2022 **0.0%**, 2023 **0.9%**, 2024 **8.9%**, 2025 **~11%**. The late-2022 dump (before mass ChatGPT use) serves as a natural control and gives zero.

Everything was computed by one person on Google Colab Pro (A100 / L4), without an own GPU. One run costs about 10–15 compute units.

---

## 0. Mini glossary

- **BPB (bits per byte)**: how many bits the model needs to encode one byte of text. A normalized loss. Lower BPB means the text is more predictable, more "familiar" to the model.
- **gap** = BPB(human) − BPB(ChatGPT) on **pairs** of texts: the same question has a human answer and a ChatGPT answer. The topic is fixed, only the author differs. The larger the gap, the more familiar ChatGPT text is to the model relative to human text.
- **Δgap**: change of the gap relative to the control model continued-pretrained on the 2021 web.
- **Continued pretraining**: further training of an already trained model on new data in the same way it was originally trained (next-token prediction).
- **Seed**: the initial value of the random number generator. Another seed means another data order and other training randomness. If a result holds on two seeds, it is not a lucky accident.
- **95% CI / 80% interval**: the range in which the true value lies with that probability. Computed here with a **paired bootstrap**: resample questions with replacement many times and see how much the estimate moves.
- **Concave curve**: grows, but ever more slowly (like √x). The first units of dose give the most.
- **Contamination**: leakage of test texts into the training data. Checked by matching 13-grams (13-word pieces).
- **TPR / FPR**: share of AI texts correctly caught / share of humans wrongly flagged as AI.

---

## 1. Idea

After the release of ChatGPT (30 November 2022) the web quickly fills with AI text. Models trained on the fresh web see this style many times. Hypothesis: such models start to find ChatGPT text **"familiar"**, i.e. they predict it more easily than human text on the same topic. This is what we call **déjà vu**.

Why it matters:
- Pretraining loss is now used as a general metric of model progress. If loss on AI text falls simply because the model has seen a lot of similar text, part of the "progress" may be a data artifact (Hofmann's hypothesis, arXiv 2612.10008, tested only on images).
- If the effect is measurable and monotone in the share of AI text, it can be **inverted**: from the strength of the effect we can estimate how much AI text a corpus contains. This is how the AI-meter came about.

---

## 2. Design: an experiment, not a correlation

We do **not** compare existing models from different years: they differ in everything at once (architecture, data, size). Instead:

- Take **one** model: **Pythia-deduped** (trained on The Pile, pre-2021 data; it has not seen AI text).
- Make several copies and continue-pretrain each on its own slice of web. **Everything is identical** (weights, LR, number of tokens, seed, batch order); **only the data source changes**:
  - `web21a`: FineWeb CC-MAIN-2021-10 (before ChatGPT);
  - `web21b`: FineWeb CC-MAIN-2021-43 (also before ChatGPT). This is the **noise control**: how much the result changes if we just take another slice of web;
  - `web25`: FineWeb CC-MAIN-2025-26 (June 2025);
  - `synth`: Cosmopedia (texts generated entirely by the LLM Mixtral). The "pure synthetic data" control.
- This is a **causal design**: the difference between web25 and web21 is caused by the data and nothing else. Noise is estimated directly (web21a vs web21b, seed 0 vs seed 1).

**Eval datasets (human / ChatGPT pairs for the same question):**
- **HC3**: 900 pairs, ChatGPT answers from December 2022 (domains open_qa, wiki_csai, reddit_eli5).
- **M4** (Wang et al., EACL 2024): 900 pairs, gpt-3.5-turbo from spring 2023, domains arXiv abstracts / WikiHow / Wikipedia, 300 pairs each. Different domains and a different ChatGPT version than HC3.

**Contamination checked:** the share of HC3 13-grams in the training data is ≤0.06%, M4 ≤0.013%, and the 2025 web is not "dirtier" than the 2021 web. The effect is not explained by verbatim leakage of eval texts.

---

## 3. Result 1: the déjà vu effect exists and is stable

Δgap = web25 minus web21, paired bootstrap over questions, 95% CI:

| check | Δgap web25 | noise (another 2021 slice or another seed) |
|---|---|---|
| Pythia-410M, 40M tokens, HC3 | **+0.030** [0.028, 0.033] | +0.001 [−0.001, +0.003] |
| Pythia-1.4B, 20M tokens, seed 0, HC3 | **+0.029** [0.028, 0.031] | 0.008 |
| Pythia-1.4B, seed 1 + other data shards, HC3 | **+0.034** [0.033, 0.036] | +0.0004 (seed 1 vs seed 0) |
| Pythia-410M, 20M tokens, second dataset **M4** | **+0.020** [0.018, 0.021] | 0.002 |

Bottom line: **2 model sizes × 2 seeds × 2 datasets**, everywhere the same sign and almost the same size. The effect is 4–10+× larger than the noise. On M4 the effect is positive in all three domains (arXiv, WikiHow, Wikipedia).

The effect appears already after the first 10M tokens (410M: +0.019) and then holds: +0.020, +0.025, +0.030, +0.030 at 10/20/30/40M tokens.

### Mechanism: the model gets used to ChatGPT, it does not degrade

Decomposition of the gap into two parts (relative to the mean of the 2021 arms):

| model | ChatGPT text, ΔBPB | human text, ΔBPB | interpretation |
|---|---|---|---|
| 410M web25 | **−0.024** (easier) | +0.006 (almost unchanged) | **déjà vu: habituation to ChatGPT** |
| 1.4B web25 | **−0.024** [−0.025, −0.023] | +0.006 [+0.004, +0.007] | the same, almost 1:1 |
| 410M synth | −0.004 | **+0.176** (much harder) | estrangement from human text |
| 1.4B synth | −0.026 | **+0.128** | the same, a bit weaker in the larger model |

So "AI data in training" produce **two different mechanisms**, and our design tells them apart:
1. **Déjà vu (habituation):** AI text gets easier, human text does not suffer. The real 2025 web produces this.
2. **Estrangement from human text:** human text gets harder. Pure synthetic data produce this.

The same picture in the log-ratio (mean log(BPB_human / BPB_ChatGPT), a measure independent of the overall loss level): 410M web25 **+0.048** [0.045, 0.050], 1.4B web25 **+0.057** [0.054, 0.059]; control web21a/web21b ±0.003…0.005.

---

## 4. Result 2: dose-response

We mixed the 2021 and 2025 web in shares 0 / 10 / 25 / 50 / 100% (by documents). Pythia-410M, 20M tokens per point, **2 seeds**. Plus a point "0%, but from another 2021 dump" as a noise estimate.

Δgap relative to the 0% point of the same seed (seed 0 / seed 1 / mean):

| share of web25 | HC3 | M4 |
|---|---|---|
| 0% (other 2021 dump, noise) | +0.0003 / +0.0046 / +0.0024 | −0.0019 / +0.0047 / +0.0014 |
| 10% | +0.0044 / +0.0054 / +0.0049 | +0.0062 / +0.0063 / +0.0063 |
| 25% | +0.0123 / +0.0173 / +0.0148 | +0.0115 / +0.0120 / +0.0117 |
| 50% | +0.0122 / +0.0137 / +0.0130 | +0.0133 / +0.0162 / +0.0148 |
| 100% | +0.0221 / +0.0312 / **+0.0267** | +0.0187 / +0.0239 / **+0.0213** |

- All points 10–100% are positive on both seeds and both datasets.
- **Concave shape:** on the mean of the two seeds, a √share fit has a squared error 1.8× lower than a line on HC3 and ~40× lower on M4 (single-seed fits in report 05 gave 2.7–14×). On M4 √share fits almost perfectly (SSE 1.5e-6 vs 63e-6 for a line). At 10% the curve reaches 18% (HC3) and 30% (M4) of the full effect on the two-seed mean. **There is no threshold**: even a small admixture of AI web already shifts the model.
- Sensitivity: 10% is borderline with noise, ≥25% is clearly visible.

---

## 5. Result 3 (main): an AI-meter for training data

### How it works
1. Take the corpus to be checked. Continue-pretrain Pythia-410M on it for **20M tokens** (~15 minutes on A100).
2. Measure the gap on 900 HC3 pairs + 900 M4 pairs. Δgap = difference from a model continued-pretrained on clean 2021 web.
3. Convert Δgap into a share with a **calibration curve**. The curve was obtained by mixing a known share of **pure ChatGPT text** (gpt-3.5-turbo answers from UltraChat 200k) into the 2021 web.

The meter needs no detector, no labels and no hand-made word lists. It measures exactly what matters for training: **how much this corpus will shift a model towards the ChatGPT style**.

### Calibration (Δgap, mean of HC3 and M4, 2 seeds)

| share of ChatGPT text | 1% | 3% | 10% | 30% |
|---|---|---|---|---|
| seed 0 | +0.0108 | +0.0146 | +0.0219 | +0.0416 |
| seed 1 | +0.0078 | +0.0083 | +0.0167 | +0.0341 |
| **mean** | **+0.0093** | **+0.0114** | **+0.0193** | **+0.0378** |

The curve is monotone and strongly concave: already 1% of pure ChatGPT text gives about half the effect of 10%. So the meter is sensitive precisely to small shares, which is the most practical range.

### Blind test (only we knew the true share)

Calibration on the mean of two seeds; the 80% interval includes the spread over questions and run-to-run noise:

| hidden | meter estimate [80%] | per seed |
|---|---|---|
| 2% | 1.0% [0.3, 4.2] | 1.0 (seed 1 only) |
| 5% | **6.2%** [2.9, 10.1] | 6.5 / 5.8 |
| 15% | **17.1%** [12.6, 21.3] | 17.1 (seed 1 only) |
| 20% | **19.6%** [15.9, 23.8] | 24.1 / 15.6 |

**All 4 true shares fall inside the 80% intervals.** Below ~3% the meter reliably separates "almost zero" from "a little", but does not give a precise share there.

### Real Common Crawl (FineWeb) by year

| dump | Δgap | share estimate [80%] | per seed |
|---|---|---|---|
| CC-MAIN-2022-49 (Nov–Dec 2022, ChatGPT released Nov 30) | +0.0017 | **0.0%** [0.0, 0.3] | 0.3 / 0.0 |
| CC-MAIN-2023-50 | +0.0089 | **0.9%** [0.4, 3.4] | 4.0 / 0.3 |
| CC-MAIN-2024-51 | +0.0183 | **8.9%** [5.5, 12.5] | 13.3 / 4.4 |
| CC-MAIN-2025-26 (one seed, from the dose-response run) | +0.0204 | **~11%** | — |

- **The 2022 dump is a natural control:** almost zero. So "just another year of web" (other topics, news) does not produce a large shift by itself.
- The growth 2022 → 2023 → 2024 → 2025 matches how ChatGPT text spread through the web.
- **Cross-check with an independent estimate.** Russell et al. (2609.40295) measure the AI share of filtered web with the Pangram detector: June 2024 **10.1%**, June 2025 **16.1%**. Our 2024 (8.9%, December 2024 dump) is of the same order. For 2025 ours is lower (~11% vs 16%). Main hypothesis: the meter is calibrated on gpt-3.5, so it measures a "gpt-3.5 equivalent", and text from newer models (GPT-4o, Claude, Llama-3) may shift the gap less.

### Comparison with a "marker words" baseline (CPU, 5000 documents per dump)

The most obvious competitor of the meter: count the frequency of "AI words" and "AI phrases" (in the spirit of Liang et al.).

| method | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| **AI-meter** | 0.0% | 0.9% | 8.9% | ~11% |
| marker **words** (delve, tapestry, meticulous…) | −0.6% | 29% | 79% | 95% |
| marker **phrases** ("it is important to note", "in conclusion", "as an AI language model"…) | 0.0% | 4.2% | 5.1% | 7.4% |

- **The word counter breaks completely** (95% in 2025 is clearly wrong): people themselves started writing "delve" etc., plus topics change. A naive word list cannot tell AI text from language drift.
- **The phrase counter** gives numbers of the same order as the meter (honestly, comparable). Advantages of the meter: (1) no hand-picked markers are needed; (2) it is **validated by a blind test** on known shares, while the phrase counter cannot be validated this way (on an artificial mixture it is linear by construction); (3) the meter directly measures the **shift of the model**, which is why the AI share of training data matters in the first place.

---

## 6. Side findings (applications of déjà vu)

**a) Perplexity detectors of AI text drift together with the data of the observer model.** A detector of the form "low BPB = AI" with a threshold calibrated on the web21 model at FPR 1%:
- 410M: the web25 model catches **+9.4 pp** more ChatGPT texts [+7.7, +11.3], FPR on humans unchanged (+0.1 [−0.2, +0.5]).
- 1.4B: **+11.8 pp** [+9.9, +13.9], FPR +0.1 [−0.2, +0.3].
- Synthetic data break the threshold calibration: with the FPR 5% threshold, synth's FPR falls to 1.6–1.8%. Takeaway: **a detector threshold cannot be transferred between model versions**, even with the same architecture.
- A separate "diff detector" log(BPB_web21 / BPB_web25) by itself separates ChatGPT from humans: AUROC **0.89** (410M) and **0.92** (1.4B), control web21a/web21b 0.58–0.61.

**b) Bias on "ties".** Take pairs where, before continued pretraining, the model barely distinguished the human and ChatGPT text (small |ΔBPB|). After web25 the model finds the ChatGPT text more likely in **70–82%** of these pairs; the control (another 2021 slice) gives **52–57%**, synth 93–96%. So habituation to ChatGPT turns directly into a preference for ChatGPT text.

---

## 7. Novelty (arXiv and web search, 10–11 December 2026)

| work | what they do | how we differ |
|---|---|---|
| **Hofmann, Déjà Vu in the Loss Curve** (2612.10008, 6 Dec 2026) | Hypothesis "loss falls because the eval set contains model outputs". Tested only on images. | The first test on real LLMs and real web text. |
| **Russell et al., How Much Is an AI Token Worth?** (2609.40295, Sep 2026, UMD + Pangram), **the main close competitor** | 800 models of 20M–973M **from scratch** on human/AI mixtures, labels from the Pangram detector. AI text makes AI text easier; human loss grows at ≥20 tokens per parameter; a mixed validation set hides the harm. | (a) **pretrained** models + continued pretraining on **natural dumps without labels**; (b) **paired** eval (topic fixed); (c) **the inverse problem: estimating the share from the loss shift** (the meter). They do not build a meter; they measure the share only with a detector. |
| Visokay et al. (2610.36631), DeGenTWeb (2605.00087) | Share of AI pages in Common Crawl by detectors (Pangram, Binoculars). | We measure not "how many pages look like AI", but how much AI text there is **by its effect on a model**. |
| Liang et al. (2403.07183, 2404.01268) | Share of AI editing from word frequencies. | This is our baseline (section 5); the word counter breaks on the web. |
| SynthSentry (2609.12353) | Ranks corpora by "synthetic contamination". | We give a share in percent with an interval and a calibration. |
| LLMSurgeon (2605.30348), Data Mixture Inference (2407.16607) | Recover the data composition of a finished model. | Conceptually close, but the problem is reversed: we look at a corpus, not at a model. |

**Verdict:**
- **The AI-meter (share of AI text from the loss shift after continued pretraining) is new.** No similar method found.
- **Déjà vu on text is partly new:** the first test of Hofmann's hypothesis on LLMs; the direction of the effect is close to Russell, but we use natural unlabeled dumps, pretrained models and paired eval.
- **Dose-response on a natural mixture with a concave shape** is not described anywhere yet, but is weak as a standalone contribution; it is the basis of the meter.
- The harm of synthetic data (Cosmopedia) to human text is already known (Russell, Kang et al., model collapse). Used only as a control.

**Framing of the paper:** "Label-free (detector-free) measurement of AI text in a corpus by how the corpus changes a model". Déjà vu = the mechanism and a test of Hofmann on LLMs. The meter = the main contribution. Russell is cited as complementary work with controlled mixtures and detector labels.

**On the apparent contradiction with Russell** (their human loss grows, ours does not): these are different regimes. They train from scratch at ≥20 tokens per parameter; we do short continued pretraining (20–40M tokens) of an already trained model. The paper explains this in one paragraph.

---

## 8. Preprint status (goal: arXiv by Sunday 13 December 2026)

**Done (experiments and numbers):**
- Causal déjà vu effect: 2 sizes, 2 seeds, 2 datasets, noise control, contamination, mechanism decomposition.
- Dose-response: 5 doses × 2 seeds × 2 datasets.
- AI-meter: calibration on 2 seeds, blind test with 4 points (all inside the intervals), Common Crawl 2022–2025, marker-word baseline.
- Side results: drift of perplexity detectors, bias on "ties".
- Novelty check and a related-work list.

**Not done:**
- **The paper text** (reports and tables exist, no manuscript yet).
- **Comparison of the meter with an ML detector** (Open Pangram or Binoculars) on the same 2022–2025 dumps. This is the reviewer's first question. Cheap: detector inference on ~5–10k documents per dump.
- (Desirable, may go to a second paper) **a generator matrix**: calibration with texts of other models (Llama, Claude, GPT-4o), to check how well the meter transfers and to explain the 2025 discrepancy with Pangram.

**Proposed plan of the first (focused) paper:**
1. Introduction: the web fills with AI text; loss as a progress metric; Hofmann's hypothesis.
2. Causal design (continued pretraining on dumps from different years).
3. Déjà vu: effect + mechanism + dose-response.
4. AI-meter: calibration, blind test, Common Crawl by year, comparison with marker words and a detector.
5. Applications: detector drift, bias.
6. Limitations and related work.

---

## 9. Caveats (honestly)

- **Meter units** are "ChatGPT-3.5 equivalent (UltraChat)", not a literal share of any AI text. Later test on another generator (dv11, Llama-3-70B-Instruct, see `experiments/dv11_cross_generator/RESULT_cross_generator.md`): hidden 5% / 15% → 8.8% / 13.3%, symmetric error factor 1.77 / 1.13 (geometric mean 1.41), pre-registered verdict inconclusive. The meter may see texts of other models and human-edited AI text more weakly or more strongly. Not tested.
- **Single-run noise is large.** Seed 1 systematically gives a smaller Δgap than seed 0 (at 30%: 0.034 vs 0.042). Single-seed estimates for dumps disagree (2024: 13.3% vs 4.4%). A number for one corpus needs ≥2 seeds. The 2025 point is still on one seed.
- **Web from different years also differs in topics**, not only in AI text. The 2022 ≈ 0 control shows this contribution is small, but does not rule it out completely.
- **Scale:** 410M and 1.4B models, 20–40M tokens of continued pretraining. No dose-response and no meter for 1.4B.
- **Scope:** natural language. The web contains almost no code, so code needs a separate design; code is not part of this work.
- Pythia may have seen the M4 human texts (Wikipedia, arXiv) in The Pile. This is the same for all arms, so we only compare Δ.

---

## 10. Technical details for reproduction

- Models: `EleutherAI/pythia-410m-deduped`, `EleutherAI/pythia-1.4b-deduped`.
- Data: FineWeb (CC-MAIN-2021-10, 2021-43, 2022-49, 2023-50, 2024-51, 2025-26), Cosmopedia web_samples_v2, UltraChat 200k (meter calibration), HC3, M4.
- 410M: LR 1e-4, cosine, 32k tokens per step, 20–40M tokens. 1.4B: AdamW8bit, 20M tokens.
- Metrics: BPB on pairs, gap, log-ratio; paired bootstrap over questions; noise estimated with separate 2021 dumps and a second seed.
- Hardware: Colab Pro, A100 / L4. Meter: ~15 minutes of A100 per corpus. One experiment (4–12 points): 10–15 compute units.
- All notebooks with outputs (`SCORES` lines) and analysis scripts are in this repository: `experiments/` (notebooks) and `analysis/` (scripts).
