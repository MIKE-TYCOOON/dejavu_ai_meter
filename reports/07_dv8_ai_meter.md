# Déjà vu dv8: an "AI-meter" for training data works (2026-12-10)

**Answering "what is this good for?" with numbers.** If we briefly continue-pretrain a small model on a corpus, the shift of gap(human − ChatGPT) tells us how much ChatGPT-like text the corpus contains.
- **Blind test.** We hid 5% and 20% ChatGPT text. The meter estimated **4.0%** (80% interval 1–9%) and **20.2%** (14–25%).
- **Real web.** Estimated "ChatGPT-equivalent share" in Common Crawl dumps: **2022 (before ChatGPT): 0.2%**, **2023: 2.0%**, **2024: 11%**. In a separate run 2025 gives ~8%.

Files: `experiments/dv8_ai_meter/dv8_ai_meter_seed0_results.ipynb` (output, all SCORES), `analysis/ai_meter_seed0.py`, `analysis/ai_meter_seed0_output.txt`. Run on A100, ~18:20–21:05 UTC.

## How the meter works
1. Take a corpus and continue-pretrain Pythia-410M on 20M tokens (~15 min on A100).
2. Measure gap = BPB(human) − BPB(ChatGPT) on 900 HC3 pairs and 900 M4 pairs. Δ = difference from a model continued-pretrained on clean 2021 web.
3. Convert Δ into a share with a **calibration curve**. The curve was obtained by mixing a known share of **pure ChatGPT text** (gpt-3.5-turbo answers from UltraChat 200k) into the 2021 web.

## Calibration (mean of HC3 and M4)

| share of ChatGPT text | 1% | 3% | 10% | 30% |
|---|---|---|---|---|
| Δgap | +0.0108 | +0.0146 | +0.0219 | +0.0416 |

The curve is monotone and strongly concave: already **1%** of ChatGPT text gives half the effect of 10%. So the meter is sensitive precisely to small shares, which is the most practical range.

## Blind test (the share was known only to us)

| truth | HC3 | M4 | HC3+M4 |
|---|---|---|---|
| 5% | 4.7% [1.6, 9.1] | 3.2% [0.6, 7.5] | **4.0% [1.0, 8.8]** |
| 20% | 20.0% [15.8, 24.9] | 20.5% [14.9, 27.6] | **20.2% [14.4, 25.1]** |

The 80% interval includes the spread over questions and the run-to-run noise σ = 0.003, which we estimated in dv7 from two seeds and two 2021 dumps.

## Applied to the real web (FineWeb / Common Crawl)

| dump | Δgap | share estimate |
|---|---|---|
| CC-MAIN-2022-49 (Nov–Dec 2022, ChatGPT released Nov 30) | +0.0046 | **0.2%** [0.0, 1.1] |
| CC-MAIN-2023-50 | +0.0129 | **2.0%** [0.5, 5.3] |
| CC-MAIN-2024-51 | +0.0232 | **11%** [6.5, 15] |
| CC-MAIN-2025-26 (from dv7, a different run) | +0.0204 | ~8% |

The 2022 dump works as a natural control: it is almost zero. So "just another year of web" does not produce a large shift by itself. The growth 2022 → 2023 → 2024 matches how ChatGPT-like text spread through the web.

## Caveats (honestly)
- The units here are "ChatGPT-3.5 equivalent (UltraChat)", not a literal share of AI text. The meter may see texts from other models and human-edited texts more weakly or more strongly.
- One seed for the calibration and for the dumps. Run-to-run noise (σ ≈ 0.003) is already in the intervals, but the 2025 point comes from a different dv7 run, so its comparison is rougher.
- Two blind points are too few to assess accuracy. 4–6 points and a second seed are needed.
- Dumps from different years differ in topics, not only in AI text. The 2022 ≈ 0 control says this effect is small but does not rule it out.
- A baseline based on "marker word" frequency (delve etc.) was not done yet: the analysis machine had no access to Hugging Face. It is 10 minutes of CPU in Colab, no GPU.

## Why this is useful (in numbers, not words)
- For someone assembling training data: in ~15 minutes of A100 the meter gives a number "how much ChatGPT style is in this corpus", with an error of ±5 pp at 20%, and is sensitive already at 1–3%.
- Unlike detectors of individual texts, it measures what matters for training: **how much the corpus will shift the model towards the ChatGPT style**. This is a direct consequence of déjà vu.

## Next steps for the paper
1. A second seed for dv8 (~10 points, ~2.5 h A100) → honest intervals and 2–4 more blind points.
2. A marker-word baseline on the same dumps (CPU).
3. Calibration with texts of another model (e.g. Llama or Claude) to check how well the meter transfers.

---
## Update 2026-12-11: second seed (dv8 seed 1) + marker-word baseline
Output: `experiments/dv8_ai_meter/dv8_ai_meter_seed1_results.ipynb`. Analysis: `analysis/ai_meter_two_seeds.py` → `analysis/ai_meter_two_seeds_output.txt`. Seed 1 for the mixing and training, on L4. The runtime dropped after 6 points; the remaining 6 were computed by a separate cell with the same code. The order of points does not affect the result: the mixing is deterministic and the seed is reset for every point.

**Calibration, Δgap (HC3+M4):** 1% +0.009, 3% +0.011, 10% +0.019, 30% +0.038 (mean of two seeds). Seed 1 is systematically lower than seed 0: at 30% it is 0.034 vs 0.042.

**Blind test, 4 points, calibration on the mean of two seeds:**

| true share | estimate [80%] |
|---|---|
| 2% (seed 1 only) | 1.0% [0.3, 4.2] |
| 5% (both seeds) | 6.2% [2.9, 10.1] |
| 15% (seed 1 only) | 17.1% [12.6, 21.3] |
| 20% (both seeds) | 19.6% [15.9, 23.8] |

All 4 true shares fall inside the 80% intervals. Below ~3% the meter separates "almost zero" from "a little", but does not give a precise share.

**Web by year (mean of two seeds):** 2022 **0.0%** [0, 0.3]; 2023 **0.9%** [0.4, 3.4]; 2024 **8.9%** [5.5, 12.5]; 2025 ~11% (one seed, dv7). The single-seed estimates for 2023/2024 disagree: 4.0 vs 0.3 and 13.3 vs 4.4. Single-run noise is large, so a number for one dump needs ≥2 seeds.

**Marker-word baseline (CPU, 5000 documents per source):**
- By words (delve, tapestry, meticulous…): 2022 −0.6%, 2023 29%, 2024 79%, 2025 95%. This is clearly nonsense: people also started using these words, plus topics change. A naive word counter breaks because of language drift.
- By phrases ("it is important to note", "in conclusion", "as an AI language model", "overall,"): 2022 0.0%, 2023 4.2%, 2024 5.1%, 2025 7.4%. The same order as the meter. Honestly: a cheap phrase baseline gives comparable numbers. The meter's advantage is that it needs no hand-picked markers, is validated by a blind test with known shares, and measures exactly what matters for training: the shift of the model. The phrase counter cannot be validated by a blind test (on a mixture it is linear by construction), and its error only shows on real drift, as with the word list.
