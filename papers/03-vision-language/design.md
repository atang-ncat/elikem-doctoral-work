# Paper 3 design: frozen foundation-model features on the Paper 1 folds

**Status.** Frozen 2026-11-05 (git tag `prereg-paper3`), before any
feature was fitted to a diagnosis label. The frozen-encoder features
(§2) were extracted before the freeze; extraction reads no labels, and the
provenance of each file is in `data/features/<encoder>.json`. Any later
change is an amendment, dated and listed in §9.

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

**Question.** Once leakage and age are controlled, can current foundation
models, including medical vision–language models, find early dementia in
2D MRI slices that a model of age and brain volume cannot? And if not, what
do their features pick up instead?

On the same subjects, classes and folds as Paper 1, we ask whether frozen
foundation-model features (a) beat the age + volume baseline, (b) add
anything to it, and (c) miss the same Very Mild people as the fine-tuned
networks.

**Place in the series.** Paper 1 shows that fine-tuned networks do not beat
age and brain volume under an honest protocol. Paper 2 shows that most
published studies do not use an honest protocol. Paper 3 asks whether
larger, pretrained and medical models change Paper 1's answer, and explains
why leaked protocols give high numbers whatever the model.

**Contributions.**

1. An honest benchmark. General, self-supervised and biomedical encoders
   (linear probes) and zero-shot vision–language models (CLIP, BiomedCLIP,
   LLaVA-Med) on Paper 1's subject-grouped, age-matched folds, compared
   with the age + volume baseline by paired bootstrap, with hypotheses
   fixed in advance.
2. Incremental value and shared errors. Whether any encoder adds to age and
   volumes, and whether the probes miss the same Very Mild people as the
   fine-tuned networks (a limit of the data, not of the method).
3. The mechanism of leaked results. How well frozen features, with no
   training on this task, recognise the person (identity retrieval) and
   predict age. If they do both, leaked splits are solvable by recognising
   people, for any architecture.
4. A check of zero-shot medical vision–language models on dementia
   staging, with fixed prompts.

**Not claimed.** A new model or state-of-the-art accuracy. A null result
under H2–H4 is reported as such, together with the mechanism (M1, M2, L);
a result against H2 or H3 is a positive finding, made more credible by the
fixed protocol.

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
| E5 | LLaVA-Med v1.5 (Mistral-7B), `microsoft/llava-med-v1.5-mistral-7b` at revision `91bb16c` | Biomedical visual instruction tuning on PMC-15M figures | Generative medical vision–language model; **zero-shot only** (§4.2) | Apache 2.0; research use only, not for clinical use |

E5 is not probed: its image tower is the OpenAI CLIP ViT-L/14-336, frozen
during LLaVA-Med training, so its image features carry no medical training.
What LLaVA-Med adds is its language model, which is tested by asking it.

Not included: DINOv3 (decided 2026-11-05); diffusion transformers (their
features depend on a noise level and a block that would have to be tuned on
our labels, and their ImageNet pretraining is covered by E1); 3D brain-MRI
foundation models (they need the OASIS-1 volumes; 3D follow-up).

Embedding (E1–E4, `src/features.py`): ResNet18 global-average-pooled
(512); torchvision ViT-B/16 CLS (768); CLIP and BiomedCLIP projected image
embedding before L2 normalisation (512); DINOv2 pooled CLS (768). Inputs
are the cache images / 255, replicated to three channels, normalised with
the encoder's own mean and standard deviation. Stored per image as float16
in `data/features/<encoder>.npy`, aligned with `data/inventory/images.csv`
(gitignored; weight and file SHA-256 in `data/features/<encoder>.json`).

## 3. Conditions

| Condition | Input to the classifier | Training |
|---|---|---|
| **P (probe, primary)** | One vector per subject: the mean embedding over all slices and repeat runs | The baseline pipeline of `src/baselines.py`: standardise, then multinomial L2 logistic regression with balanced class weights; C from {1e-4, 1e-3, 0.01, 0.1, 1} by inner stratified 5-fold CV on the training subjects (macro-F1) |
| **S (slice probe, secondary)** | One vector per slice | The same pipeline fitted on slices (subject-grouped inner CV); subject score = mean of slice logits, as in Paper 1 |
| **P+B (incremental)** | Age, nWBV, eTIV, plus the first k principal components of the subject embedding (k from {4, 8, 16, 32}; PCA fitted on training subjects only) | The same pipeline; k and C chosen jointly by inner CV |
| **Z (zero-shot, floor)** | CLIP and BiomedCLIP text prompts (§4.1); LLaVA-Med question (§4.2) | None; no OASIS label is used |
| **L (leaked slice probe, mechanism)** | Slice vectors, image-level random split as in Paper 1's leaked protocol | Condition S on the leaked split |

The outer folds, cohorts and scoring are exactly those of Paper 1:
`data/folds/folds.csv` (5 × 5), age ≥ 60 primary, full cohort secondary,
one prediction per subject.

Probes are fitted on the three-class task (ND / VMD / MD). The binary score
is P(VMD) + P(MD), as in Paper 1.

## 4. Zero-shot prompts (fixed now)

### 4.1 CLIP and BiomedCLIP

Three templates × three classes; a class score is the mean over the
templates, slice scores are averaged per subject, and the prompts are not
tuned:

- "an axial brain MRI of a {c}"
- "a T1-weighted MRI slice of the brain of a {c}"
- "brain MRI showing {c}"

with c ∈ {"cognitively normal older adult", "person with very mild
dementia", "person with mild Alzheimer's dementia"}.

Similarity is the cosine between the L2-normalised image and text
embeddings, times the model's logit scale; class probabilities are the
softmax over the three classes.

### 4.2 LLaVA-Med

Each slice is padded to a square (as configured, `image_aspect_ratio =
pad`; our slices are already square) and resized to 336 px by the model's
image processor. The conversation uses the model's Mistral instruction
format:

`[INST] <image>\nThis is an axial T1-weighted MRI slice of the brain of an
older adult. Which best describes this person? {options} Answer with the
letter only. [/INST]`

with `{options}` = "A. cognitively normal B. very mild dementia C. mild
dementia" in one of three cyclic orders (normal / very mild / mild; very
mild / mild / normal; mild / normal / very mild). For each order the score
of a class is the log-probability of its letter as the first answer token;
the three orders cancel position bias, and a class's slice score is the mean
of its three log-probabilities. Class probabilities are the softmax of these
scores; slice scores are averaged per subject, as for the other conditions.
No answer text is generated or parsed, and the prompt is not tuned. If the
three letters together receive < 50% of the first-token probability on most
slices, this is reported (the model is not following the format), not
fixed.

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

## 6. Hypotheses

- **H1.** Zero-shot is near chance. For CLIP, BiomedCLIP and LLaVA-Med,
  the AUC CI includes 0.5 or the balanced accuracy is below 0.40.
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
| Zero-shot | `src/zeroshot.py` (CLIP, BiomedCLIP); `src/zeroshot_llavamed.py` (bf16, four GPUs) | Minutes; LLaVA-Med about 260k forward passes, roughly an hour |
| Paired comparisons and figures | reuse `src/paired.py`, `src/secondary.py`, `src/metrics.py` | Minutes |

New dependencies (installed 2026-11-05): `open_clip_torch` 3.3.0 (CLIP and
BiomedCLIP from the Hugging Face hub), `transformers` 5.22.1 (DINOv2,
LLaVA-Med), and `timm` 1.0.31 (upgraded from 0.6.13; not used by Paper 1).
The weight hashes are recorded with each output. LLaVA-Med is loaded from
the official checkpoint at the pinned revision; if its weights must be
mapped onto a `transformers` model class, the mapping is checked by
reproducing an example answer from the model card or repository before
any OASIS slice is scored.

Sanity checks before the freeze (label-free):

- The feature rows match the inventory order (hash).
- There are no NaN or constant dimensions.
- M2 can run before the freeze; it uses identity, not diagnosis.

## 8. Decisions taken at the freeze (2026-11-05)

1. E1 (frozen ImageNet) is kept: the clean frozen-vs-fine-tuned contrast.
2. DINOv3 is not added.
3. LLaVA-Med is included as zero-shot only (§4.2); it is not probed.
4. Diffusion transformers are not included (§2); mentioned as future work.
5. Condition S (slice probe) is kept as secondary.
6. Framing: honest benchmark plus mechanism (§1), with equal weight.
7. The fallback, as in the research plan: if every condition is null, this
   becomes a dissertation chapter rather than a standalone paper. The
   identity and age analyses (M1, M2), together with Paper 1, may still make
   a short paper on *why* leaked splits work.

## 9. Amendments

| Date | Section | Change | Reason |
|---|---|---|---|
| 2026-11-06 | §3, §5 (post hoc, before any run) | Additions A1–A6 below, after the frozen results were in (results committed 2026-11-05). Recorded here before the first new job starts; every result from them is labelled post hoc. | Reviewer comments on the frozen results: make the nulls interpretable (A1, A3, A4), measure the scan-level split that Paper 2 cannot (A2), and report two outcomes so that they cannot be misread (A5, A6) |

### 9.1 Post hoc additions (2026-11-06)

Fixed before any of them is run. Hypotheses H1–H5 and the frozen outcomes
are unchanged; these are reported in a separate, labelled section.

**A1. Zero-shot positive control (age).** The same zero-shot pipelines on a
contrast the features are known to encode (M1: age R² 0.80–0.88).
- Subjects: full cohort, age < 40 ("young") versus age ≥ 60 ("older"); ages
  40–59 are excluded. Primary: all such subjects; secondary: Non-Demented
  subjects only (removes diagnosis from the older group).
- CLIP and BiomedCLIP: the three §4.1 templates unchanged, with
  c ∈ {"young adult", "older adult"}; the rest of §4.1 unchanged (mean over
  templates, slice scores averaged per subject, softmax).
- LLaVA-Med: the §4.2 protocol with the question "This is an axial
  T1-weighted MRI slice of the brain of an adult. Which best describes this
  person? A. young adult B. older adult Answer with the letter only." in
  both option orders (position bias cancels); every slice of the included
  subjects; letter mass recorded.
- Outcome: subject-level AUC of P(older), with a 2,000-resample subject
  bootstrap CI. The control works if the CI lies above 0.5.
- Interpretation fixed now: if the control works and dementia (H1) does not,
  the zero-shot null is about dementia, not a broken pipeline; if the control
  also fails, the zero-shot results are uninterpretable and are reported as
  such.

**A2. Scan-level split (condition R).** The unit is a scan, i.e. one repeat
run within a session (`session`, `repeat` in the inventory); all slices of a
run stay together, but the runs of one person fall on both sides. The
second-session reliability subset (19 subjects) is treated the same way
(each run of each session is a unit); a session-level (visit) split is not
measured, as too few subjects have two sessions. Runs are assigned to 5
folds at random per CV repeat; otherwise exactly condition L (slice probe,
same classifier and C grid, inner CV grouped by run, subject score = mean of
its out-of-fold slice logits within a repeat), all five encoders, both
cohorts.
- Expectation fixed now: from M2 (identity retrieval across runs 0.88–0.98),
  R is close to L, far above S; the ordering S < R ≤ L on subject-level AUC
  and three-class balanced accuracy is the prediction.

**A3. Raw-pixel probe (encoder `pixels_56`).** The M2 raw-pixel reference
(cache slice block-averaged to 56 × 56, z-scored within the head) as a
fifth-and-a-half "encoder", saved as `data/features/pixels_56.npy`.
- P on pixels: subject mean of the pixel vectors, then standardise, PCA with
  k ∈ {4, 8, 16, 32} and the P classifier, k and C chosen jointly by the
  same inner CV as P+B (PCA fitted on training subjects only).
- P+B on pixels: exactly the P+B pipeline with the pixel vector as the
  embedding.
- Compared with the baseline (Q1, Q3) and with each P probe (paired).

**A4. Brain volume in the features (M3).** As M1 (ridge from the subject
embedding, Non-Demented subjects, Paper 1 subject folds, alpha by inner
CV), with targets:
- nWBV;
- nWBV with age partialled out (residual of a linear fit of nWBV on age,
  fitted on the training subjects of each fold);
- eTIV (head size, roughly independent of age: tests whether the features
  encode anatomy at all, not only age).
Out-of-fold R², all five encoders and `pixels_56`, both cohorts.

**A5. Threshold-free three-class metric.** Macro one-vs-rest AUC of the
three-class probabilities (ND, VMD, MD), from the existing predictions, for
Q1–Q3 with the same paired bootstrap. Interpretation fixed now: if DINOv2's
Q2 gain in three-class balanced accuracy is also seen in macro AUC, it is
ranking and can be reported as a result; if not, it is an operating-point
effect and is reported with A6.

**A6. Very Mild recall in context.** Very Mild recall is reported only
beside the per-class recalls (ND, VMD, MD) and Very Mild precision of the
same model; the headline three-class outcome is balanced accuracy. The
LLaVA-Med letter mass (§4.2) is reported per slice as a distribution
(median, quartiles, share of slices under 0.5), as the design's criterion
is "on most slices".
