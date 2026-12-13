# dv8 seed 2 + Binoculars: RESULT (2026-12-13)
Output: dv8_ai_meter_seed2_binoculars_results.ipynb (A100-80GB, full configuration: Falcon-7B bf16, 2000 docs per dump, 1000 UltraChat). Analysis: `python3 analyze_three_seeds_binoculars.py dv8_ai_meter_seed2_binoculars_results.ipynb` → analyze_three_seeds_binoculars_output.txt.
All 13 seed-2 points finished (~12.7 min per point, 2.76 h of training), Binoculars on all 8 sources, no errors.

## AI-meter, 3 seeds (calibration = mean of three seeds)
Calibration Δgap (HC3+M4): 1% +0.0086, 3% +0.0121, 10% +0.0210, 30% +0.0391.

| blind point | estimate [80%] | seeds |
|---|---|---|
| 2% | 1.8% [0.7, 3.8] | 1,2 |
| 5% | 6.0% [3.7, 8.4] | 0,1,2 |
| 15% | 17.5% [14.1, 20.7] | 1,2 |
| 20% | 20.7% [17.5, 24.2] | 0,1,2 |

All 4 true shares are inside the 80% intervals (as with 2 seeds), and the intervals are narrower.

| dump | meter, 3 seeds [80%] | per seed (0/1/2) |
|---|---|---|
| CC-MAIN-2022-49 | 0.2% [0.0, 0.6] | 0.3 / 0.0 / 0.9 |
| CC-MAIN-2023-50 | 1.9% [0.8, 3.7] | 3.5 / 0.3 / 3.9 |
| CC-MAIN-2024-51 | 9.0% [6.5, 12.0] | 11.8 / 3.7 / 12.1 |
| CC-MAIN-2025-26 | 12.4% [9.8, 15.6] | 9.4 / 16.0 / 12.1 |

(2025: seeds 0/1 from dv7/dv7 seed 1, mix100 vs mix000; seed 2 is its own y2025 point.) Seed 1 is systematically lower on 2024.

## Binoculars (Hans et al. 2024, thresholds from the official repo)
Sanity: on HC3 it flags 99.9% of ChatGPT answers, but also 7.6% (low-fpr) / 19.4% (acc) of HC3 humans; M4 ChatGPT 75.9% / 88.3%, humans 0.2% / 2.0%; UltraChat 90.7% / 94.2%; web21 0.8% / 3.8%.
AI share per dump (share of documents, corrected as (flag − FPR_web21)/(TPR_UltraChat − FPR_web21), 80% bootstrap):

| dump | low-fpr | acc | own threshold at 1% FPR | meter |
|---|---|---|---|---|
| 2022 | −0.2% | −0.1% | −0.1% | 0.2% |
| 2023 | 3.5% [2.8,4.2] | 4.3% | 3.7% | 1.9% |
| 2024 | 6.6% [5.7,7.5] | 9.1% | 7.3% | 9.0% |
| 2025 | 7.7% [6.8,8.5] | 11.3% | 8.6% | 12.4% |

Raw flagged shares (no correction): low-fpr 0.6/3.9/6.7/7.7%, acc 3.7/7.6/12.0/14.1%.

## Conclusion
- The meter and Binoculars agree: both ≈0 on 2022, monotone growth, 2024–2025 in the 7–12% range. The meter is within the spread of Binoculars thresholds on 2024–2025 and lower on 2023.
- Pangram (Russell et al.): June 2024 10.1%, June 2025 16.1%. Both our methods are lower on 2025; the difference is in units (share of documents / "gpt-3.5 equivalent" / Pangram tokens) and in the detector.
- Caveats: Binoculars gives a share of documents, the meter gives a token-weighted "ChatGPT-3.5 equivalent"; the Binoculars correction is calibrated on UltraChat (the same source as the meter). 2000 docs per dump, first 512 tokens.
