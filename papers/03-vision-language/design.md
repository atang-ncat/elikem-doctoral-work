# Paper 3 design: frozen foundation-model features on the Paper 1 folds

**Status.** Draft, 2026-11-04; encoder decisions 2026-11-05. When agreed, freeze it with a tag
(`prereg-paper3`) before any feature is fitted to a label. Extracting
features is label-free and may start before the freeze; fitting probes may
not.

## 1. Why this paper, given Paper 1

In Paper 1, once leakage and age were removed (age ≥ 60, subject-grouped
5 × 5 CV), four fine-tuned 2D networks did not reach a logistic regression
on age, nWBV and eTIV (AUC 0.65–0.66 vs 0.72). Very Mild recall stayed at
0.38–0.42.

That result has two readings:

- **The signal is not in these slices.** No 2D slice model can extract it.
- **Fine-tuning on ≈130 training subjects is the bottleneck.** A large
  network fits identity and noise faster than disease. Features learned
  elsewhere, and only read out by a linear probe, might do better.

Paper 3 tests the second reading. If frozen features from general,
self-supervised and biomedical encoders also stay at or below the baseline,
the first reading becomes much more likely, and the conclusion of Paper 1
holds across training regimes.

**Question.** On the same subjects, classes and folds as Paper 1, do frozen
foundation-model features (a) beat the age + volume baseline, (b) add
anything to it, and (c) miss the same Very Mild people as the fine-tuned
networks?

## 2. Encoders

All are used frozen, at 224 px, with the encoder's own intensity
normalisation. Each slice comes from the Paper 1 cache (head crop, pad to
square, 224 px, uint8), replicated to three channels.

| # | Encoder | Pretraining | Role | Licence |
|---|---|---|---|---|
| E1 | ImageNet ResNet18 and ViT-B/16 (torchvision) | Supervised, ImageNet | The same initialisation as Paper 1, without fine-tuning: isolates the effect of fine-tuning | BSD |
| E2 | CLIP ViT-B/16 (OpenAI) | Image–text, web | General vision–language | MIT |
| E3 | BiomedCLIP ViT-B/16 | Image–text, PubMed Central figures | Biomedical vision–language | MIT |
| E4 | DINOv2 ViT-B/14 | Self-supervised, natural images | Strong general features without language | Apache 2.0 |

Decided 2026-11-05: E1 is kept; DINOv3 is not added. Brain-MRI
foundation models are mostly 3D and need the OASIS-1 volumes, so they belong
with the 3D follow-up, not here. Still open: LLaVA-Med and diffusion
transformers (§8).

Embedding: the CLS or pooled image embedding (512–768 dimensions), stored
per image as float16 in `data/features/<encoder>.npy`, aligned with
`data/inventory/images.csv` (gitignored; SHA-256 recorded).

## 3. Conditions

| Condition | Input to the classifier | Training |
|---|---|---|
| **P (probe, primary)** | One vector per subject: the mean embedding over all slices and repeat runs | The baseline pipeline of `src/baselines.py`: standardise, then multinomial L2 logistic regression with balanced class weights; C from {1e-4, 1e-3, 0.01, 0.1, 1} by inner stratified 5-fold CV on the training subjects (macro-F1) |
| **S (slice probe, secondary)** | One vector per slice | The same pipeline fitted on slices (subject-grouped inner CV); subject score = mean of slice logits, as in Paper 1 |
| **P+B (incremental)** | Age, nWBV, eTIV, plus the first k principal components of the subject embedding (k from {4, 8, 16, 32}; PCA fitted on training subjects only) | The same pipeline; k and C chosen jointly by inner CV |
| **Z (zero-shot, floor)** | CLIP and BiomedCLIP text prompts (§4) | None; no OASIS label is used |
| **L (leaked slice probe, mechanism)** | Slice vectors, image-level random split as in Paper 1's leaked protocol | Condition S on the leaked split |

The outer folds, cohorts and scoring are exactly those of Paper 1:
`data/folds/folds.csv` (5 × 5), age ≥ 60 primary, full cohort secondary,
one prediction per subject.

Probes are fitted on the three-class task (ND / VMD / MD). The binary score
is P(VMD) + P(MD), as in Paper 1.

## 4. Zero-shot prompts (fixed now)

Three templates × three classes; a class score is the mean over the
templates, slice scores are averaged per subject, and the prompts are not
tuned:

- "an axial brain MRI of a {c}"
- "a T1-weighted MRI slice of the brain of a {c}"
- "brain MRI showing {c}"

with c ∈ {"cognitively normal older adult", "person with very mild
dementia", "person with mild Alzheimer's dementia"}.

## 5. Outcomes and comparisons

The primary outcomes are those of Paper 1, at the subject level, as means
over repeats with 2,000-resample paired subject bootstrap CIs:

1. Binary CDR 0 vs ≥ 0.5: AUC.
2. Three-class balanced accuracy.
3. Very Mild recall.

The comparisons:

- **Q1 (probe vs baseline).** Each P probe vs the age + nWBV + eTIV
  baseline: the paired difference, with the `src/paired.py` machinery.
- **Q2 (frozen vs fine-tuned).** Each P probe vs each grouped Paper 1
  model: the paired difference. E1 vs its fine-tuned counterpart is the
  cleanest contrast.
- **Q3 (incremental value).** P+B vs the baseline: does any encoder add to
  age and volumes?
- **Q4 (error overlap).** For the Very Mild subjects, each subject's miss
  rate over repeats, for every model. Reported as:
  - Cohen's κ between the binary miss indicators of the probes and the
    Paper 1 models;
  - the overlap of the subjects missed by all models;
  - a table of the age, MMSE and nWBV of always-missed vs sometimes-caught
    Very Mild subjects (descriptive).

Two mechanism analyses (secondary, descriptive) tie the paper to Paper 1:

- **M1 (age in the features).** A ridge regression from the subject
  embedding to age, for ND subjects (grouped CV): R² and MAE. High R² shows
  the features encode the age shortcut.
- **M2 (identity in the features).** For each slice of repeat run 1, the
  nearest neighbour (cosine) among the other runs' slices at the same index:
  the top-1 rate at which it is the same participant. A high rate shows that
  leaked splits can be solved by recognising the person, with no training at
  all. Condition L gives the same thing as accuracy.

## 6. Hypotheses (to freeze)

- **H1.** Zero-shot is near chance. For every encoder, the AUC CI includes
  0.5 or the balanced accuracy is below 0.40.
- **H2.** At age ≥ 60, no P probe exceeds the baseline AUC with a paired CI
  that excludes zero.
- **H3.** At age ≥ 60, no P+B model exceeds the baseline AUC with a paired
  CI that excludes zero.
- **H4.** Very Mild recall is below 0.5 for every P probe at age ≥ 60.
- **H5.** Condition L reaches slice accuracy > 0.95, and M2 identity
  retrieval exceeds 0.9 for every encoder.

These are predictions, not conclusions: the paper reports whichever way
they come out. A result against H2 or H3 is the interesting one.

## 7. Implementation and compute

| Step | Script | Cost |
|---|---|---|
| Extract features | `src/features.py --encoder ...` (batched, bf16, one GPU) | About 86k images × 5 encoders; minutes per encoder |
| Probes P, S, P+B, L | `src/probes.py` (CPU, joblib over folds) | P and P+B take seconds per fold. S runs on about 33k (age ≥ 60) to 69k (full) training slices per fold × 768 dimensions, which takes minutes per fold |
| Zero-shot | `src/zeroshot.py` | Minutes |
| Paired comparisons and figures | reuse `src/paired.py`, `src/secondary.py`, `src/metrics.py` | Minutes |

New dependencies (installed 2026-11-05): `open_clip_torch` 3.3.0 (CLIP and
BiomedCLIP from the Hugging Face hub), `transformers` 5.22.1 (DINOv2), and
`timm` 1.0.31 (upgraded from 0.6.13; not used by Paper 1). Record the weight
hashes.

Sanity checks before the freeze (label-free):

- The feature rows match the inventory order (hash).
- There are no NaN or constant dimensions.
- M2 can run before the freeze; it uses identity, not diagnosis.

## 8. Decisions before freezing

1. ~~Keep E1 (frozen ImageNet).~~ Kept (2026-11-05).
2. ~~Add DINOv3 or not.~~ Not added (2026-11-05).
3. LLaVA-Med (v1.5, Mistral-7B). Its image tower is the OpenAI CLIP
   ViT-L/14-336, kept frozen during LLaVA-Med training, so probing it adds no
   medical knowledge. Proposed: use it only as a generative zero-shot
   condition (Z-gen), with one fixed question and the class scored by the
   log-likelihood of the three fixed answers (no free-text parsing).
   Research-only licence; check it before the freeze.
4. Diffusion transformers (e.g. DiT). Proposed: not included. Their
   features depend on a noise level and a block that would have to be tuned,
   and they are trained on ImageNet, which E1 already covers.
5. Keep condition S (slice probe) as secondary or drop it to save time.
6. The fallback, as in the research plan: if every condition is null, this
   becomes a dissertation chapter rather than a standalone paper. The
   identity and age analyses (M1, M2) together with Paper 1 may still make a
   short paper on *why* leaked splits work.
