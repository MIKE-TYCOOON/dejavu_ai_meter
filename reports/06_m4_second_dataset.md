# Déjà vu on a second dataset (M4), 2026-12-10

**One-line summary:** the effect replicated on a second, independent set of human/ChatGPT pairs. After continued pretraining on the 2025 web, gap(human − ChatGPT) on M4 grew by **+0.020 [+0.018, +0.021]**, while the noise between two slices of the 2021 web is **0.002**. On HC3 in the same run the effect is **+0.022**, i.e. almost the same.

## Data and design
- **M4** (Wang et al., EACL 2024): for the same prompt there is a human text and a gpt-3.5-turbo text (spring 2023). We took 900 pairs from three domains not present in HC3: arXiv abstracts, WikiHow, Wikipedia, 300 pairs each. Sampled with seed 0, length over 200 characters, truncated to 1500 (as in HC3). File: `experiments/m4_second_dataset/m4_pairs.json`.
- The models come from the dv7 mixing run: Pythia-410M, 20M tokens per point, seed 0. Points:
  - `mix000`: 0% of 2025 web, dump 2021-10;
  - `mix000b`: 0% of 2025 web, dump 2021-43. This is the **noise control**;
  - `mix010`, `mix025`, `mix050`, `mix100`: share of 2025 web (CC-MAIN-2025-26) 10, 25, 50 and 100%.
- There was no separate GPU run: the M4 eval was built into dv7, which cost about +1 CU.
- **Contamination**, i.e. a check whether M4 texts appear verbatim in the training data: the share of matching 13-grams is at most 0.013% in all three sources (web21, web21b, web25).

## Results (end of training, step 610; compared with the mean of the two 2021 points; paired bootstrap over 900 pairs, 95% CI)

| point | M4 Δgap | Δhuman | ΔChatGPT | HC3 Δgap (same run) |
|---|---|---|---|---|
| noise (2021-43 − 2021-10) | −0.002 [−0.003, −0.001] | −0.022 | −0.020 | +0.000 |
| 10% web25 | +0.007 [+0.006, +0.008] | +0.004 | −0.003 | +0.004 |
| 25% | +0.013 [+0.011, +0.014] | +0.018 | +0.006 | +0.012 |
| 50% | +0.014 [+0.013, +0.016] | −0.009 | −0.024 | +0.012 |
| **100%** | **+0.020 [+0.018, +0.021]** | −0.005 | **−0.025** | **+0.022** |

For reference, the absolute gap on M4: base +0.318, mix000 +0.345, mix100 +0.364.

**Dose-response on M4:** the gap grows monotonically with the share of 2025 web. Slope over 6 points +0.019 per 100%, correlation 0.91. Halfway through training (step 305) there is growth too (slope +0.016, correlation 0.82), but there the 50% point is below the 25% point.

**By domain (100% vs the 2021 mean):**
- arXiv: +0.014 [0.012, 0.016];
- WikiHow: +0.023 [0.021, 0.026];
- Wikipedia: +0.022 [0.019, 0.024].

All three domains are positive. But the noise between 2021 dumps within one domain reaches ±0.009, so arXiv is only about 1.5× above noise. The most reliable effect is on WikiHow and Wikipedia.

## Decomposition (where the gap comes from)
At 100% 2025 web ChatGPT text got easier by −0.025, while human text barely changed (−0.005). This is the same picture as on HC3 in dv5 and dv6: the model **gets used to ChatGPT**, i.e. déjà vu.

**Caveat:** when the 2021 dump changes, the overall BPB level of both text types shifts by ~0.02, for human and ChatGPT at the same time. So Δhuman and ΔChatGPT separately are noisy: e.g. the 25% point gives +0.018 and +0.006. The **difference (gap)** itself is stable because the common shift cancels out in it. The main metric here is the gap.

## Caveats (honestly)
- Only one model (410M) and one seed. No synth arm and no 1.4B model on M4.
- The ChatGPT texts in M4 were generated in spring 2023 (in HC3 it is December 2022–January 2023), but by a model of the same generation, gpt-3.5-turbo.
- The Wikipedia and arXiv human texts may have been in The Pile, on which Pythia was originally trained. This is the same for all arms, so we only compare shifts (Δ) between arms.
- The effect at 20M tokens (+0.02) is smaller than in dv5 at 40M (+0.03). On HC3 in this run it is the same, so it is about training length, not the dataset.

## Conclusion
The question "is this a quirk of HC3" is answered: on M4 (three other domains, other prompts, another generation time) web25 gives a gap shift of the same sign and almost the same size, about 10× larger than the data noise, with a monotone dose-response.

Files:
- `experiments/m4_second_dataset/analyze_m4.py`, `experiments/m4_second_dataset/analyze_m4_vs_two_controls.py` (analysis scripts);
- `*_output.txt` (full output);
- `experiments/dv7_dose_response/dv7_dose_response_results.ipynb` (notebook with outputs).
