# dv9 genre control: RESULT (2026-12-13, A100, runtime shut down)
Prereg: PREREG_genre.md. Output: dv9_genre_control_results.ipynb. Analysis: `python3 analyze_genre.py dv9_genre_control_results.ipynb` → analyze_genre_output.txt.

## How different the 2021 and 2025 genre mixes are (WebOrganizer, share of tokens)
- Format, TV 0.141: Personal Blog 14.2→9.3%, Product Page 14.2→17.4, Knowledge Article 5.2→8.1, Tutorial 5.9→8.8, Nonfiction 8.2→10.3, Spam/Ads 6.7→4.7.
- Topic, TV 0.099: Games 2.8→6.0, Finance&Business 10.0→12.8, Literature 4.1→2.1, Entertainment 6.6→4.9.
- So the reviewer's suspicion is right about the mix: the 2025 web has more tutorials and "explanatory articles".
- Resampling quality: TV format ≤0.014, topic ≤0.015, joint ≤0.033; shortfall 0.6% (web21) / 2.1% (web25). Passes the 0.03 threshold.

## Gap human−ChatGPT, bits/byte, step 610

| | HC3 | M4 |
|---|---|---|
| web21 (6 earlier runs) | 0.3946 (SD 0.0028) | 0.3463 (SD 0.0030) |
| web25 (2 earlier runs) | 0.4197 | 0.3655 |
| E = web25 − web21 | +0.0251 | +0.0191 |
| rw21 (2021 with the 2025 genre mix), s0/s1 | 0.3909 / 0.3885 | 0.3472 / 0.3422 |
| rw25 (2025 with the 2021 genre mix), s0/s1 | 0.4138 / 0.4106 | 0.3587 / 0.3637 |
| R21 = share of the effect from genre alone | −0.19 [−0.41, −0.01] | −0.09 [−0.38, 0.16] |
| R25 = effect kept with the 2021 genre mix | 0.70 [0.52, 0.92] | 0.78 [0.52, 1.10] |

CI: bootstrap over pairs + run-to-run noise (SD of 6 controls).

Decomposition rw25 vs web21: HC3 Δhuman +0.000, Δgpt −0.017; M4 Δhuman +0.002, Δgpt −0.013 → the same déjà vu pattern (ChatGPT gets easier, human stays the same).

## Verdict per prereg
"The effect is NOT about genre": R21 ≤ 0.33 and R25 ≥ 0.67 on both datasets: met (by point estimates).
Honestly: the lower CI bound of R25 is 0.52, i.e. genre/topic may account for up to ~30% of the effect (in the worst case about half); changing the 2021 genre mix alone does not produce the effect (R21 ≈ 0 or slightly below).
For the paper: "reweighting over 576 topic×format cells does not reproduce the shift (R21 −0.19/−0.09), while web25 with the 2021 mix keeps 70–78% of the effect".
