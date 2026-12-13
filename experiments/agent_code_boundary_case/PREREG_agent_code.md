# PREREG: CODE déjà vu, clean test (fixed 2026-12-11 ~02:55 UTC, before any measurement)

Question: if agent-written code gets into the training data, does it become "easier" for the model than human code of the same era (déjà vu on code, the mechanism)?

Design: Pythia-410M-deduped, continued pretraining with 20M tokens per point (as in dv7/dv8), seed 0, L4.
- c0: 100% 2021 code (codeparrot/github-code-clean, files 100–109)
- c0b: 100% 2021 code (files 500–509), noise estimate
- ag10: 90% c21a + 10% agent code
- ag30: 70% c21a + 30% agent code
- base: no continued pretraining
Agent code: added lines from commits of agent PRs (AIDev v5, pr_commit_details); PRs from the 109 pilot repos are excluded.
Eval: 742 pilot snippets (A agent 308, H human 2025–26 323, O pre-2022 111), bpb, steps 305/610.

Metric: gap = bpb(H) − bpb(A), mean over repos. Main metric: Δgap(ag30) = gap(ag30) − mean(gap(c0), gap(c0b)) at step 610, ADJUSTED for shape (the same regression as in the pilot's shape analysis: length, comments, tests, docstrings, indentation, line length, language, repo effects; fitted on H+O). Uncertainty: bootstrap over repos (95% CI).

- GO (the mechanism exists on code): CI of Δgap(ag30) > 0, Δgap(ag30) > 3·|gap(c0b) − gap(c0)|, and Δgap(ag10) has the same sign.
- NO-GO: CI of Δgap(ag30) includes 0.
- Otherwise: grey zone.
Control: O (pre-2022 code) should not move the same way as A.

What the test does NOT show: whether agent code is present in natural 2025–26 data (there is no natural 2025 code corpus). This is a test of the mechanism plus a calibration of its size.
Hard deadline: points that do not finish before 09:25 UTC are skipped (order: c0, ag30, c0b, ag10).
