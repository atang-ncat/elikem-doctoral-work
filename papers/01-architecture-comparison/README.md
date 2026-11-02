# Paper 1 — Leakage, age, and the early-stage ceiling

Question: how much of reported OASIS-1 staging performance is explained by
slice leakage and by age, per architecture and per class, and what remains
for Very Mild once both are removed?

- Models: ResNet18, DenseNet121, EfficientNet-B0, ViT-B/16; the snnTorch SNN
  only with measured compute/energy cost, otherwise dropped.
- Every model is trained under both the leaked slice split and the
  subject-grouped repeated k-fold protocol.
- Baselines: age only, and age + nWBV + eTIV, on the same folds.
- Classes scored: Non-Demented, Very Mild, Mild (plus binary CDR 0 vs ≥ 0.5).
  Moderate Dementia is two subjects and is reported as cases.
- Results for the full cohort and an age ≥ 60 cohort.

Prior work to go beyond: Yagis et al. 2021; Wen et al. 2020.

LaTeX and the empty results tables go in this directory. Do not train until
`src/` emits committed fold files.
