# Déjà vu: AI text in pretraining data, and a label-free AI-meter for web corpora

**Question.** The web now contains a lot of ChatGPT-generated text. If a language model is trained on a recent web crawl,
does ChatGPT-style text become *easier* (lower loss) for it, while human text stays the same? We call this the
**déjà vu effect**. If the effect is measurable and grows with the share of AI text, it can be inverted: from how much
a corpus shifts a small model, we can estimate how much ChatGPT-like text the corpus contains, **without a detector and
without labels**. We call this tool the **AI-meter**.

**Design (causal, not correlational).** One base model (Pythia-deduped, trained on The Pile, pre-2021) is copied and
continued-pretrained on different data sources. Everything is identical (weights, LR, token budget, seed, batch order)
except the data source:

- `web21a`, `web21b`: FineWeb CC-MAIN-2021-10 / 2021-43 (before ChatGPT). Two dumps give a direct noise estimate.
- `web25`: FineWeb CC-MAIN-2025-26.
- `synth`: Cosmopedia (fully LLM-generated text), a "pure synthetic" control.

**Metric.** Bits per byte (BPB) on paired texts: the same question answered by a human and by ChatGPT.
`gap = BPB(human) − BPB(ChatGPT)`; `Δgap` = gap of a branch minus gap of the 2021-web control. Eval sets:
**HC3** (900 pairs, ChatGPT Dec 2022) and **M4** (900 pairs, gpt-3.5-turbo 2023, arXiv / WikiHow / Wikipedia).
Uncertainty: paired bootstrap over questions plus run-to-run noise (second dump, second/third seed).

All runs were done on Google Colab Pro (A100 / L4), ~10–15 compute units per experiment.

## Main results

| | Result |
|---|---|
| Déjà vu effect | `web25` vs `web21`: Δgap **+0.030** [0.028, 0.033] (410M, HC3); noise between two 2021 dumps ≤ 0.007 |
| Replication | Pythia-1.4B: +0.029 (seed 0), +0.034 (seed 1); second dataset M4: +0.020 [0.018, 0.021] |
| Mechanism | `web25`: ChatGPT text gets easier (ΔBPB −0.024), human text almost unchanged (+0.006). `synth` is different: human text gets much harder (+0.18 at 410M) |
| Dose-response | mixing 2021/2025 web at 0/10/25/50/100%: monotone, concave (√-shape fit: squared error 1.8× lower than a line on HC3, ~40× on M4), 2 seeds × 2 datasets |
| AI-meter, blind test | hidden 2 / 5 / 15 / 20% ChatGPT text → estimated 1.8 / 6.0 / 17.5 / 20.7% (3 seeds), all inside 80% intervals |
| AI-meter on Common Crawl | 2022: 0.2%, 2023: 1.9%, 2024: 9.0% [6.5, 12.0], 2025: 12.4% [9.8, 15.6] (3 seeds) |
| vs. Binoculars detector | Binoculars (corrected share of documents): 2022 ≈ 0, 2023 3.5–4.3%, 2024 6.6–9.1%, 2025 7.7–11.3%. Consistent with the meter |
| Other generator (Llama-3-70B) | hidden 5% / 15% Llama-3-70B-Instruct text → estimated 8.8% / 13.3%; symmetric error factor 1.77 / 1.13 (geometric mean 1.41). Pre-registered verdict: inconclusive (5% just outside its 80% interval) |
| Genre control | Reweighting 2021 web to the 2025 topic×format mix does not reproduce the effect (R21 = −0.19 HC3 / −0.09 M4); 2025 web with the 2021 mix keeps 70–78% of it |
| Boundary case: agent code | 30% agent-written code in training: Δgap −0.005 [−0.016, +0.005] → no effect on code (pre-registered NO-GO) |

## Experiments

Folder names: **dv = déjà vu experiment N** (dv1 … dv11, in the order they were run). dv1–dv4 are an early correlational pilot
with existing pretrained models; it was noisy and led to the causal design used from dv5 on.

| Folder | What was tested | Main result | Key files |
|---|---|---|---|
| `experiments/dv1_4_pilot_pretrained_models/` | Early, noisy pilot (kept for completeness, not used for the main claims): compare existing pretrained models from different years on human vs AI code and HC3 | Correlational design is noisy: no time trend on code; HC3 trend driven by one model family. Motivated the causal design | `dv1_pilot_collect_and_score.ipynb`, `dv3_score_model_ladder_embedded_data.ipynb`, `dv4_recheck_and_hc3_did.ipynb`, `pilot_scores.json`, `dv4_scores.json`, `dv4_part*.csv` |
| `experiments/dv5_continued_pretraining_410m/` | Causal test: Pythia-410M, 4 branches × 40M tokens | Δgap +0.030 on HC3, noise ≤ 0.007; mechanism decomposition | `dv5_continued_pretrain_results.ipynb`, `dv5_summary.csv`, `dv5_curves.png` |
| `experiments/dv6_scale_1_4b/` | Same at Pythia-1.4B (20M tokens), two seeds; contamination check (13-gram) | +0.029 / +0.034; HC3 13-gram overlap ≤ 0.06%, web25 not dirtier | `dv6a_*`, `dv6b_*`, `dv6c_seed1_results.ipynb`, `dv6_summary.csv` |
| `experiments/dv7_dose_response/` | Dose-response, 0–100% web25, 2 seeds | Monotone, concave; 10% at the edge of noise, ≥ 25% clear | `dv7_dose_response_results.ipynb`, `dv7_dose_response_seed1_results.ipynb` |
| `experiments/m4_second_dataset/` | Second eval set (M4), added to dv7 | Effect positive in all 3 M4 domains | `m4_pairs.json`, `analyze_m4*.py` |
| `experiments/dv8_ai_meter/` | AI-meter: calibration with pure ChatGPT text (UltraChat) at 1/3/10/30%, blind test, CC dumps 2022–2025; seed 2 + Binoculars comparison | See table above | `dv8_ai_meter_seed0_results.ipynb`, `dv8_ai_meter_seed1_results.ipynb`, `dv8_ai_meter_seed2_binoculars_results.ipynb`, `RESULT_seed2_binoculars.md` |
| `experiments/dv9_genre_control/` | Is the effect just a genre/topic shift? (WebOrganizer classifiers, reweighting) | Pre-registered verdict "not genre" met | `PREREG_genre.md`, `RESULT_genre.md`, `dv9_genre_control_results.ipynb` |
| `experiments/agent_code_boundary_case/` | Boundary case: does agent-written code in training make agent code easier? | Pre-registered NO-GO: no effect on code. Shows where déjà vu does not appear | `PREREG_agent_code.md`, `RESULT_agent_code.md`, `agent_code_results.ipynb` |
| `experiments/dv10_ai_text_filter_pilot/` | Pilot: remove the 25% most "AI-like" web25 pages (our scorer vs a detector) | **Running, no results yet.** Notebook without outputs | `PREREG_filter.md`, `dv10_filter_pilot.ipynb`, `analyze_filter.py` |
| `experiments/dv11_cross_generator/` | Does the meter (calibrated on ChatGPT text) work on text of another model? 5% and 15% Llama-3-70B-Instruct answers mixed into 2021 web, seeds 0 and 2 | Effect has the same sign; meter error within ~1.8× (over-estimates 5%, slightly under-estimates 15%). Pre-registered verdict: inconclusive | `PREREG_cross_generator.md`, `RESULT_cross_generator.md`, `dv11_cross_generator_results.ipynb`, `analyze_cross_generator.py` |
| `analysis/` | Applications on saved per-text BPB: detector drift, audit, preference bias, dose-response and meter tables | e.g. at FPR 1% web25 raises detector TPR by 9–12 pp; on "tie" pairs web25 prefers ChatGPT 70–82% vs 52–57% for the control | `*.py` with matching `*_output.txt` |
| `paper/` | Figures for the paper | | `figs/dose_response.pdf`, `figs/meter.pdf`, `make_figs.py` |
| `reports/` | Write-ups per experiment | `00_results_summary.md` is the full summary | |

## Repository layout

```
experiments/   one folder per experiment: notebooks with outputs, pre-registrations, results, per-experiment analysis
analysis/      cross-experiment analysis scripts and their saved outputs (*_output.txt)
paper/         figures and the script that draws them
reports/       detailed reports, one per experiment
```

Result notebooks are the downloaded Colab notebooks **with outputs**. Per-text scores are printed inside them as lines
`SCORES|<arm>|<step>|<base64(gzip(json))>`, so every number can be recomputed from the notebooks alone.

## How to reproduce

**Re-run the analysis (CPU, minutes).**

```bash
pip install numpy scipy pandas matplotlib
cd analysis && python ai_meter_two_seeds.py          # AI-meter, 2 seeds   -> compare with ai_meter_two_seeds_output.txt
python dose_response_two_seeds.py                          # dose-response, 2 seeds
python detector_eval.py; python corpus_audit.py; python preference_bias.py
cd ../experiments/dv8_ai_meter && python analyze_three_seeds_binoculars.py dv8_ai_meter_seed2_binoculars_results.ipynb
cd ../dv9_genre_control && python analyze_genre.py dv9_genre_control_results.ipynb
cd ../m4_second_dataset && python analyze_m4_vs_two_controls.py ../dv7_dose_response/dv7_dose_response_results.ipynb
cd ../dv11_cross_generator && python analyze_cross_generator.py dv11_cross_generator_results.ipynb
cd ../../paper && python make_figs.py
```

Scripts find notebooks by file name anywhere under `experiments/`. Re-running them on the saved notebooks reproduces
the saved `*_output.txt` files. Exception: `experiments/dv1_4_pilot_pretrained_models/analyze_dv4.py` needs the dv4 notebook with
outputs, which was not kept; its results are saved in `dv4_scores.json` and `dv4_part*.csv`.

**Re-run an experiment (GPU).** Open a notebook in Google Colab, choose an A100 or L4 runtime, and run all cells.
Eval data are embedded in the notebooks (base64) and training data are streamed from the Hugging Face Hub
(FineWeb, Cosmopedia, UltraChat), so no Google Drive is needed. Typical cost: 1–3 hours on A100, ~10–20 compute units.
The newer notebooks (dv8 seed 2, dv9, dv10) stop on purpose if they get a T4 (too slow / out of memory).

## Notes and limitations

- Meter units are "ChatGPT-3.5-equivalent share" (calibrated on UltraChat gpt-3.5 answers), not a literal share of any AI text.
  On Llama-3-70B-Instruct text the meter errs by up to ~1.8× (dv11), so for other generators read estimates as approximate.
- Models are small (410M–1.4B) and continued pretraining is short (20–40M tokens).
- No file in this repository is larger than 5 MB.
