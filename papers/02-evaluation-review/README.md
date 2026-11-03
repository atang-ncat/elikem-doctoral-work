# Paper 2 — Evaluation review

Systematic methodological review (PRISMA 2020, OSF-registered) of
evaluation practice in deep-learning classification of Alzheimer’s disease
and MCI from structural MRI, 2018–2026: split unit and its verifiability,
early-stage reporting, external validation, and whether leakage-prone
studies report higher accuracy.

- Screening guide: [`screening_guide.md`](screening_guide.md) (criteria, borderline cases, calibration, random-sample procedure)
- Protocol: [`protocol.md`](protocol.md) (v1.2, frozen by tag `prereg-paper2`; OSF registration deferred)
- OSF registration text: [`osf_registration.md`](osf_registration.md) (field by field, for the Generalized Systematic Review Registration template)
- Reviewer: A. Tang (sole reviewer, all stages)
- Screening: random sample in a fixed, committed order
  (`search/screening_order.csv`) until 50 eligible studies per period,
  using offline labelling pages built by `search/make_label_page.py`
- Known items: [`known_items.csv`](known_items.csv), the existing
  collection classified against the criteria (15 in scope: 3 seed,
  12 validation)
- Search and screening files: [`search/`](search/) (merge and file-building
  scripts, PRISMA counts, known-item recall)
- Seed and related-work notes: local Drive dump, `Papers comparison/`, and
  `../../legacy/manuscript_review.md`

No GPU dependency; runs alongside Paper 1.
