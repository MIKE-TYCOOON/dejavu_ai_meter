# Novelty check: déjà vu and the AI-meter (2026-12-11)

Search over arXiv and the web, 10–11 December 2026. Literature only, no new runs.

## Summary in three lines
1. **There is one very close paper we did not know about:** Russell et al., *How Much Is an AI Token Worth?* ([arXiv 2609.40295](https://arxiv.org/abs/2609.40295), 30 Sep 2026, UMD + Pangram). They trained 800 models on "human + AI web text" mixtures and showed that AI text makes AI text easier for the model, and that a mixed validation set hides the harm. This overlaps with our déjà vu dose-response and with the idea of "honest validation".
2. **The AI-meter (estimating the AI-text share from the loss shift after continued pretraining) remains new.** We did not find a similar method. All estimates of the AI share of the web are made with detectors (Pangram, Binoculars) or word frequencies (Liang).
3. **For the paper to be novel, its center has to move to the meter** and to what our design offers (pretrained models, natural unlabeled dumps, paired texts). The déjà vu dose-response is presented as a confirmation of Hofmann on real LLMs and as the basis of the meter, always citing Russell.

---

## 1. Closest work (what they do, how we differ)

| Work | What they do | How we differ |
|---|---|---|
| **Hofmann, Déjà Vu in the Loss Curve** [2612.10008](https://arxiv.org/abs/2612.10008) (6 Dec 2026) | Hypothesis "loss falls because the eval set contains model outputs". Tested only on images (ImageNet, teacher → student). | We test it on real LLMs and real web text. We found no other tests on text. |
| **Russell et al., How Much Is an AI Token Worth?** [2609.40295](https://arxiv.org/abs/2609.40295) | 800 models of 20M–973M trained **from scratch**. Human/AI mixtures with ratios r from 0 to 64. AI labels come from the Pangram detector. Findings: all models with AI text lower the loss on AI text; loss on human text grows at ≥20 tokens per parameter; a mixed validation set hides the harm in 95.5% of cases; the FineWeb and DCLM filters let AI text through 2.3× and 9.8× more often. AI share in filtered web by Pangram: June 2024 **10.1%**, June 2025 **16.1%**, Aug 2026 **31.1%**. | They use detector labels and train from scratch on constructed mixtures. We use: (a) **pretrained** Pythia models and continued pretraining on **natural** dumps without labels; (b) eval on **pairs** (the same question answered by a human and by ChatGPT), so the topic is fixed; (c) **the inverse problem**: estimating the share from the loss shift. They do not build a meter: they measure the share only with Pangram. |
| **Visokay et al., The uneven rise of AI-generated web content** [2610.36631](https://arxiv.org/abs/2610.36631) | Share of AI pages in Common Crawl 2019–Aug 2026 with the Open Pangram and Binoculars detectors, with a Bayesian correction for detector errors. Aug 2026: ~24% of pages. No model training. | We measure not "how many pages look like AI" to a detector, but how much AI text there is **by its effect on a model**. |
| **DeGenTWeb** [2605.00087](https://arxiv.org/abs/2605.00087) | Sites where almost all text is AI (Binoculars + SVM). Common Crawl: 2.0% of sites at the end of 2022 → 20.9% at the start of 2026. | Same difference: a detector vs a training-based method. |
| **Liang et al.** [2403.07183](https://arxiv.org/abs/2403.07183), [2404.01268](https://arxiv.org/abs/2404.01268) | Share of AI editing in reviews and papers from word frequencies (distributional MLE, i.e. fitting the share at which word frequencies match best). | A word-frequency method vs a training-based method. Should be used as a baseline. |
| **SynthSentry** [2609.12353](https://arxiv.org/abs/2609.12353) | A "synthetic contamination" score for a corpus from statistics (lexical diversity, perplexity spread under small models). Does not estimate a share, only ranks corpora. | We estimate the share in percent, with an interval and a calibration. |
| **LLMSurgeon** [2605.30348](https://arxiv.org/abs/2605.30348) (ACL 2026); **Data Mixture Inference** [2407.16607](https://arxiv.org/abs/2407.16607) (NeurIPS 2024) | Recover the composition of a model's training data: from its generations or from its BPE tokenizer. The AI-text share is not considered. | Conceptually closest to the meter ("learn the data composition from model behaviour"), but the problem is reversed: they look at a finished model, we look at a corpus. |
| **Model collapse:** Shumailov [2305.17493](https://arxiv.org/abs/2305.17493), Gerstgrasser [2404.01413](https://arxiv.org/abs/2404.01413), Dohmatob [2410.04840](https://arxiv.org/abs/2410.04840); synthetic data in pretraining: Kang et al. [2510.01631](https://arxiv.org/abs/2510.01631) | Training on synthetic data degrades the model. Pure "textbook" synthetic data is worse than a mixture. | Our finding "Cosmopedia makes human text harder" is already known here. |
| **Source bias in retrieval:** Dai et al. [2310.20501](https://arxiv.org/abs/2310.20501), Perplexity-Trap [2503.08684](https://arxiv.org/abs/2503.08684), Xion & Nejdl [2602.10833](https://arxiv.org/abs/2602.10833) | Retrievers rank AI text above human text. Explained by perplexity or by training. | Our test "on ties web25 picks ChatGPT in 70–82%" is close to this, but we use an LM, not a retriever, and have a web21 control. |
| **Filtering AI text:** Drayson et al., *MGT detection prevents model collapse* (EMNLP 2025); Mohri et al., *A Bitter Lesson for Data Filtering* [2605.19407](https://arxiv.org/abs/2605.19407); DSIR [2302.03169](https://arxiv.org/abs/2302.03169) | Detector → resampling of the data against collapse. Mohri: at large compute filters stop helping (AI text is not filtered). DSIR: data selection by the ratio of two models. | Our "anti-déjà vu filter" (a scorer from two small LMs) is essentially a variant of DSIR / Binoculars. The filter itself is not new. |
| **Context:** OpenAI "Perplexity and Intelligence" (22 Nov 2026), Anthropic's reply with its own loss curve (4 Dec 2026) | Labs propose pretraining loss as a general metric of progress. | This makes the question "does loss fall because of AI text in the eval set" very timely. Hofmann writes exactly about these curves. |

What could not be read: the arXiv page of 2612.10008 hit the rate limit of the download service (a limit on the service side, not the site). The content of Hofmann is taken from an earlier reading of the paper and its abstract on opentrain.ai.

---

## 2. Verdict for each of our claims

| # | Our claim | Verdict | Why |
|---|---|---|---|
| 1 | Continued pretraining of Pythia on the 2025 web (vs 2021) makes ChatGPT texts easier while human texts barely change (HC3, M4) | **Partly new** | Russell showed the same direction ("AI text makes AI text easier") in controlled mixtures with detector labels. New in our work: natural dumps **without labels**, pretrained models, paired eval. The first test of Hofmann's hypothesis on text. |
| 2 | Dose-response: the gap grows with the share of 2025 web, the curve is concave; 2 seeds, 2 datasets | **Partly** | Russell also have a dose-response over the AI share, but with detector labels and training from scratch. Our concave curve on a natural mixture with paired eval is not described anywhere yet. Weak as a standalone contribution, but a necessary basis of the meter. |
| 3 | Synthetic data (Cosmopedia) make human text harder | **Already known** | Russell (harm of AI text to human loss), Kang et al. 2510.01631, model collapse. Keep only as a control ("synthetic data ≠ 2025 web"). |
| 4 | **AI-meter:** ChatGPT-equivalent share from the gap shift after short continued pretraining, UltraChat calibration, blind test 5%→4.0%, 20%→20.2% | **New** (no such method found) | All share estimates are made with detectors (Pangram, Binoculars) or word frequencies (Liang). We found no training-based share estimate. Conceptually closest: SynthSentry (no percentages), LLMSurgeon / Data Mixture Inference (a different problem). |
| 5 | Web by year: 2022 0.2%, 2023 2%, 2024 11%, 2025 ~8% | **The question is studied; the answer by our method is new** | Russell, Visokay, DeGenTWeb already give curves by year. **Good news:** our 2024 is 11%, Russell (Pangram) 10.1%, so they match. **Problem:** our 2025 is ~8%, theirs 16.1%, i.e. 2× lower. The paper has to explain this (see below). |
| 6 | Detector: web25 raises TPR by 9–12 pp; synth breaks the threshold calibration | **Partly** | That perplexity detectors depend on the observer model is known (Binoculars 2401.12070 and benchmarks). That the observer "drifts" with the year of its data we did not find stated directly. A good side result, but not the center of the paper. |
| 7 | Bias: on tie pairs web25 picks ChatGPT 70–82% vs 52–57% for the control | **Partly** | Close to source bias (2310.20501, 2503.08684) and LLM-judge self-preference (2410.21819). We have a causal control (web21 vs web25), which is a plus. |
| 8 | Future E1: does the FineWeb-Edu filter concentrate AI text? | **Almost done by others** | Russell: FineWeb lets AI text through 2.3× more often, DCLM 9.8×. Klimaszewski & Andruszkiewicz (ACL 2026): LLM paraphrasing raises the FineWeb-Edu score. FineWeb-Edu alone does not seem to have been measured with a detector, but the contribution would be small. |
| 9 | Future E2: anti-déjà vu filter | **Mostly done by others** | Detector-based filtering: Drayson (EMNLP 2025), Russell's recommendation, the MAI filter. A scorer from two LMs = a variant of DSIR / Binoculars. Only the comparison "detector vs our scorer" on the paired gap would be new. |
| — | The idea of "honest validation (measure human and AI loss separately)" from an earlier design | **Already done** | Russell recommend exactly this and show that a mixed validation set hides the harm in 95.5% of cases. |

---

## 3. What to do so the paper clearly differs

**New framing of the paper.** "Label-free (detector-free) measurement of AI text in a corpus by how the corpus changes a model". Déjà vu (claims 1–2) comes as the mechanism and as a test of Hofmann on LLMs. The meter (claims 4–5) is the main contribution. Russell is cited as complementary work with controlled mixtures and detector labels.

Concrete steps, by importance:
1. **Compare the meter with a detector on the same dumps** (mandatory). Run Open Pangram (EditLens, Llama-3.2-3B, used by Visokay and Russell) or Binoculars on a sample of our 2022/2023/2024/2025 dumps. This gives one table "meter vs detector vs marker words (Liang)". Without it this is the reviewer's first question. Cheap: inference on ~5–10k documents.
2. **Explain the 2025 discrepancy (8% vs 16%).** Main hypothesis: the meter is calibrated on gpt-3.5 (UltraChat, HC3, M4), so it measures the "gpt-3.5-like share". Text from newer models (GPT-4o, Claude, Llama-3) may shift the gap less. Test: a generator matrix, i.e. calibration on texts from several models (~10 CU). If the hypothesis holds, that is a result too: the meter measures the "equivalent of a specific generator". This is more honest and more useful than a single number.
3. **Show where the meter is more useful than a detector.** Options: (a) paraphrased or "humanized" AI text, on which detectors fail; (b) the meter predicts harm to the model (shift of human BPB or gap) better than the detector share. One such result is enough to give the method its own niche.
4. **Reconcile with Russell on harm to human text.** For them harm appears at ≥20 tokens per parameter from scratch; for us continued pretraining on 20M tokens shows no harm. One paragraph explaining that these are different regimes; otherwise it looks like a contradiction.
5. **Cut E1/E2.** E1 with a detector is already in Russell. E2 only makes sense as a comparison "detector filter vs déjà vu scorer filter" on the paired gap. If compute is short, drop them.
6. **Related work** should be built around the table in section 1. Russell, Hofmann, Visokay, Liang are mandatory.

**Honest risk.** Russell came out on 30 September and is gaining attention fast. A similar "training-based meter" may appear at any moment. The novelty of the method holds for now, but the preprint should not be delayed.
