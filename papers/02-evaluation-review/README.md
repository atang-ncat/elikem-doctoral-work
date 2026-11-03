# Paper 2 — Evaluation review

Systematic methodological review (PRISMA 2020, OSF-registered) of
evaluation practice in deep-learning classification of Alzheimer’s disease
and MCI from structural MRI, 2018–2026: split unit and its verifiability,
early-stage reporting, external validation, and whether leakage-prone
studies report higher accuracy.

- Protocol: [`protocol.md`](protocol.md) (draft v0.1, not yet registered)
- Screening: ASReview LAB 3.0.8, two independent screeners (Elikem,
  A. Tang). Second screener runs [`asreview_lab.sh`](asreview_lab.sh) on
  the project server (localhost only; SSH tunnel to port 5000)
- Known items: [`known_items.csv`](known_items.csv), Elikem’s collection
  classified against the criteria (15 in scope: 3 seed, 12 validation)
- Seed and related-work notes: local Drive dump, `Papers comparison/`, and
  `../../legacy/manuscript_review.md`

No GPU dependency; runs alongside Paper 1.
