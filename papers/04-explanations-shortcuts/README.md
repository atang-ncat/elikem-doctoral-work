# Paper 4: explanations and known shortcuts

Working title: *Can Explanation Maps Catch a Shortcut? Leakage, Age and
Planted Artefacts in Dementia MRI Classifiers*

Can explanation methods tell a valid dementia-MRI classifier from one whose
performance comes from a known shortcut (participant leakage, age)? Paper 1's
leaked, grouped and matched-control models, and its two cohorts, supply the
ground truth.

- `lit_check.md`: literature check and gap statement (2026-12-09).
- `feasibility.md`: retraining budget, volumes and masks.
- `analysis_plan.md`: draft plan; fixed by the tag `prereg-paper4` before
  any main run. No OSF registration.

A second, parallel check from the same starting prompt was merged on
2026-12-09 (Rumala hold-out detail, OASIS `.t4` mask route, shared image
set, artefact starting values, Adebayo test conditions, control region).
Its unverified statements are listed in `lit_check.md`.

Code: `src/paper4_*.py` (Paper 1 to 3 code is not modified). Reports:
`reports/paper4/`. Manuscript: `manuscript/main.tex` (Paper 1's `arxiv.sty`).
Run `python make_paper4.py` there for all numbers, tables and figures, then
`tectonic main.tex`. The journal version is `manuscript/neuroinformatics/`
(Springer Nature `sn-jnl`, December 2024, APA, two columns with `iicol`). Both versions share
`abstract.tex`, `body.tex`, `statements.tex`, `ack.tex` and `appendix.tex`:
edit those, then build both. The methodology figure is
`manuscript/diagrams/pipeline.tex`.

Runs: one job at a time, detached (`nohup setsid nice -n 19 ionice -c3`),
`OMP_NUM_THREADS=2`; nothing runs without asking first.
