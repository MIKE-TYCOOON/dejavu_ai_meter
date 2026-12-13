# CODE déjà vu: result (2026-12-11, L4, 05:50–07:55 UTC, 125 min)
Output in `agent_code_results.ipynb` (cell 11), analysis in `analyze_agent_code.py` → `analyze_agent_code_output.txt`. The criterion was written down in advance in PREREG_agent_code.md.

**VERDICT per PREREG: NO-GO.** Main metric: shape-adjusted Δgap(H−A) for ag30 vs the mean of c0/c0b, step 610. Result: **−0.005 [−0.016, +0.005]**, the CI includes 0. For ag10: +0.000 [−0.008, +0.009]. Without adjustment: ag30 −0.003 [−0.015, +0.008]. Noise c0 vs c0b: 0.002.

**What actually happened.** 30% agent code in training lowers the bpb of fresh 2025–26 code by about 0.05, but **equally for agent code (A −0.049) and human code (H −0.051)**. Old code (O, pre-2022) barely moves (−0.006). So agent code teaches the model "modern code": new libraries, APIs, formatting. A distinctive "agent style" that the model later recognizes (like the ChatGPT style in prose) is not visible at the loss level.

**Caveats:**
- The agent training corpus is entirely OpenAI Codex: the first 2 row groups of AIDev, 7.1M tokens. The A eval set is mostly Claude (80 of 109 repos). But in repos with non-Claude agents the effect is also ≈0 (−0.001).
- One seed, 410M, 20M tokens. 2021 code is whole files, agent code is diff fragments.
- Human 2025–26 code (H) may itself contain unlabelled AI assistance (autocomplete). Then A and H are "really" similar, and that is part of the answer.

**For the paper:** a boundary condition of déjà vu. The effect appears where generated text has a distinctive style (ChatGPT prose). On agent code it is reproduced neither in the wild (pilot on 15 models) nor in controlled continued pretraining.
