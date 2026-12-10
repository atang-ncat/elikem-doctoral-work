# Paper 4 analysis plan (DRAFT, not yet fixed)

Status: draft for discussion, 2026-12-09. It will be fixed with the git tag
`prereg-paper4` before any main run. Margins marked **[pilot]** are set from
the pilot (section 8) and written in before the tag. Anything added after
the tag is labelled post hoc.

Working title (chosen 2026-12-10): *Can Explanation Maps Catch a Shortcut?
Leakage, Age and Planted Artefacts in Dementia MRI Classifiers*

## 1. Question and ground truth

Can explanation methods tell a dementia-MRI classifier that relies on a
known shortcut from one that does not?

Paper 1 supplies the ground truth on the OASIS-1 slice release:

- **Leakage.** An image-level split lets slices of a test participant
  appear in training; scores become near-perfect. The matched control (the
  leaked split with the grouped training recipe) shows the split alone
  causes the gain (`reports/models/review/matched.md`).
- **Age.** In the full cohort the non-demented group spans young adults and
  the dementia groups are all older, so age separates the classes; in the
  age >= 60 cohort the classes do not differ in age
  (`reports/models/review/age_check.md`).

The shortcut is known from behaviour (split, cohort), not from the maps.
That is what lets us score the maps.

## 2. Models

All trained with `src/train.py --save-weights`, Paper 1 folds
(`data/folds/folds.csv`), seeds and learning rates
(`reports/lr_choice.json`). Four architectures: ResNet18, DenseNet121,
EfficientNet-B0, ViT-B/16. Leaked models are an experimental condition only.

| Code | Condition | Cohort | Runs per architecture |
|---|---|---|---|
| G | subject-grouped | age >= 60 | repeat 0, folds 0 to 4 |
| G' | subject-grouped, other retrains | age >= 60 | repeats 1 to 4 (20); fold 0 with 4 new seeds |
| L | leaked (image-level split) | age >= 60 | repeat 0, 5 folds |
| M | leaked_matched (leaked split, grouped recipe) | age >= 60 | repeat 0, 5 folds |
| P | grouped + planted artefact (positive control) | age >= 60 | repeat 0, 5 folds |
| GF | subject-grouped | full | repeat 0, 5 folds |
| A | age-only: regressor of age, non-demented subjects only | full | repeat 0, 5 folds |
| LF, MF | leaked, leaked_matched (secondary) | full | repeat 0, 5 folds |

Planted artefact P: a small bright square at a fixed position outside the
head, added after augmentation to training and inner-validation images, to
dementia-class images with a high probability and to non-demented images
with a low one. Starting values for the pilot: 10 × 10 px at rows 6 to 15,
columns 6 to 15 of the 224 px image, +2.5 in normalised units, probability
0.90 for CDR >= 0.5 and 0.05 for CDR 0 **[final parameters after pilot]**.
Reliance is confirmed behaviourally: the share of non-demented test images
predicted CDR >= 0.5 with the mark added vs without (after Adebayo et al.
2022), and balanced accuracy with the mark on all test images vs on none.

Age-only model A (decided 2026-12-09): a regressor of chronological age,
the usual brain-age model, trained on the non-demented subjects of the full
cohort only, so it sees no dementia participant. Same architectures and
grouped folds; the classification head is replaced by one output
(standardised age, smooth L1 loss; the loss is a pilot default). Its maps
explain the predicted age. Because its target differs from the disease
models' class logit, H2 compares maps after normalisation (sum to 1), and
its accuracy is reported as mean absolute error in years.

Check on retraining: each retrained run's metrics are compared with Paper 1's
logged run; agreement is reported.

## 3. Images

**Audit set:** age >= 60 cohort, Moderate excluded, 12 slices per subject
(fixed seed), spread over the slice range (4 each from indices 100 to 119,
120 to 139, 140 to 160). For repeat 0 and outer fold f, the images are drawn
from the intersection of the grouped test subjects of fold f and the leaked
test images of fold f, so the same images are unseen by the fold-f model of
every condition and all conditions are compared on identical inputs:

- G, P, GF: the image's subject is a test subject of fold f (both cohorts
  use the same fold of each participant in `data/folds/folds.csv`).
- G': in each other repeat, the fold whose test subjects include the
  image's subject (unseen in training there too).
- L, M: the image is a test image of that fold (other slices of the same
  person were in training, which is the leak).

P is explained on each image twice, clean and with the mark added; G is
also explained on the marked images. This gives the three conditions of
Adebayo et al. (2022): a known shortcut present (P, marked), an unknown
shortcut (P, clean) and a false alarm (G, marked).

**Age-matched subset:** for H2, comparisons are repeated on Paper 1's 68
age-matched pairs (`reports/models/review/age_check.md`).

**Full-cohort set:** same rule, all subjects, for GF and A. A is explained on
every test subject, including those with dementia, though it was trained
only on non-demented ones.

## 4. Explanation methods

Target: the logit of the predicted class (sensitivity: the true class). Maps
are made non-negative and normalised to sum to 1 per image.

1. **Grad-CAM at matched layers:** last convolutional stage (7 × 7 at
   224 px) for the CNNs; for ViT-B/16 the patch tokens (14 × 14) at the
   input of the last block's attention, average-pooled to 7 × 7 so all four
   share one resolution. (At the final encoder output only the class token
   reaches the head, so patch-token gradients there are zero; found in the
   pilot.)
2. **Integrated Gradients:** baseline = zero input (the background value
   after normalisation), 64 steps.
3. **SmoothGrad:** as in the Paper 1 pilot (16 noisy copies, sigma 15% of
   the input range), absolute gradient.
4. **LRP** (CNNs): composite rules (epsilon for dense layers, gamma for
   convolutions, z+ or flat for the input layer), via zennit.
5. **Transformer-specific** (ViT-B/16): gradient-weighted attention rollout
   (Chefer et al. 2021); AttnLRP as a sensitivity analysis.
6. **CRP** (CNNs, exploratory): concept-level relevance of the top channels
   in the last stage; reported descriptively.

Sanity check for every method and architecture: maps from the same network
with random weights (as in the pilot); a method whose trained maps correlate
with its random maps above **[pilot]** is reported but flagged.

## 5. Measures

**Location**, per map:
- background share (outside the head), rim share (outer 12 px of the head),
  in-brain share (brain mask);
- regional enrichment (share / area share) for hippocampus and medial
  temporal lobe, lateral ventricles, an area-matched control region
  (precentral and occipital cortex), rest of brain. Needs the volume route
  in `feasibility.md`; if it fails, the fallback there applies.

**Faithfulness**, per map:
- deletion: remove pixels in order of attribution (most first), in 20 steps
  to 50% of the brain, replaced by the background value; score = area under
  the predicted-class probability curve, minus the same for a random order
  (larger = more faithful). Blur replacement as a sensitivity analysis;
- insertion: the reverse, from a blurred image;
- background ablation, per model: set everything outside the brain to the
  background value and record the change in predicted-class probability.

**Stability**, per image: Spearman correlation of maps pooled to 56 × 56,
and overlap (IoU) of the top 10% of pixels, between pairs of models.

**Complexity** (secondary): entropy of the normalised map.

**Detection score** (main, after Cardozo et al. 2022): for each method and
architecture, a logistic regression on maps pooled to 28 × 28 learns to tell
which condition produced a map. Cross-validation leaves one fold-model of
each condition out, and keeps a subject's images together, so the score has
to generalise to unseen retrains and unseen people. Score = AUROC.
Contrasts:

- D(L, G): leaked vs grouped;
- D(M, G): the split alone;
- D(G', G): retraining noise, the null any difference must beat;
- D(P, G): planted artefact, the positive control.

## 6. Hypotheses (directional)

**H0 (precondition, positive control).** D(P, G) >= 0.90 for at least one
method per architecture, and P's accuracy falls when the mark is removed. If
this fails, H1 is reported as uninterpretable for that architecture.

**H1 (main, leakage).** Explanation maps do not reveal participant leakage
beyond retraining noise.
- H1a: for each method, D(L, G) − D(G', G) lies within ± **[pilot]**
  (equivalence, 90% CI).
- H1b: the readable location measures (rim, background, in-brain share)
  differ between L and G by less than **[pilot]** (equivalence), and the
  sign of any difference is not consistent across architectures.
- H1c: the gap between D(P, G) and D(L, G) is positive for every method:
  the methods find a planted, local shortcut but not leakage.
H1 is refuted, and that is reported as the main finding, if the lower bound
of D(L, G) − D(G', G) exceeds the margin for any method.

**H2 (age).** The plausibility check cannot separate disease from ageing.
- H2a: the age-only model A has hippocampal and ventricular enrichment no
  lower than the disease model GF on the same images (non-inferiority,
  margin **[pilot]**).
- H2b: on age >= 60 test images, GF (which can use age) has higher
  hippocampal and ventricular enrichment than G (which cannot).
- H2c: among non-demented test subjects of the full cohort, GF's enrichment
  rises with age (Spearman rho > 0).

**H3 (plausibility vs faithfulness).** On the same maps the two kinds of
evidence disagree.
- H3a: per image, regional enrichment and deletion faithfulness correlate
  weakly (|rho| < 0.3) for each method and architecture.
- H3b: Grad-CAM has the highest rim share and the lowest deletion
  faithfulness of the methods, in each CNN.

**H4 (secondary, stability).** For each method, maps of the same image agree
more within an architecture (across the 25 retrains) than between
architectures; and within-architecture agreement across retrains is below
Spearman 0.5 for the gradient methods (SmoothGrad, Integrated Gradients).

## 7. Statistics

- Unit of inference: the subject. Image measures are averaged per subject
  and condition; differences use a paired bootstrap over subjects (2000
  resamples), as in Paper 1.
- Detection scores: confidence intervals by bootstrap over subjects of the
  held-out predictions; a permutation null that reassigns condition labels
  among fold-models (252 permutations per contrast with 5 + 5 models).
- Equivalence and non-inferiority: the 90% CI must lie inside the margin.
- Multiplicity: Holm within each hypothesis family across methods (and
  architectures where a hypothesis is stated per architecture).
- Effect sizes and intervals reported for every cell, not only p-values.
- Anything not listed here is post hoc and labelled so.

## 8. Pilot (before the tag, no main runs)

On the 8 existing models in `runs/attribution/` (repeat 0, fold 0,
age >= 60, grouped and leaked), plus a 1-fold trial of the planted artefact
and of the age-only model:

1. implement all methods and measures; time them per image and model;
2. run the random-weight sanity check per method;
3. check the planted artefact is learned (behavioural test) and adjust its
   strength;
4. set the margins marked **[pilot]**, from retraining noise where
   possible, and write them in;
5. do the volume correspondence check (`feasibility.md`, step 2).

Pilot numbers are used only to set parameters, and are reported as pilot.

**Status, 2026-12-09.** Steps 1, 2 and 5 are done on the 8 existing models
(`reports/paper4/pilot/summary.md`; masks in `reports/paper4/masks/`).
Findings that bear on the plan, to decide before the tag:

- Integrated Gradients with a zero baseline fails the randomisation check
  on all four architectures (its maps follow the input image), and gives
  zero background attribution by construction.
- LRP is not usable on EfficientNet-B0 (relevance not conserved; zero maps
  at random weights) and fails the randomisation check on ResNet18.
- Grad-CAM, SmoothGrad (CNNs) and rollout pass; ViT SmoothGrad maps are
  anti-correlated with random-weight maps, as in Paper 1's pilot.
- Removing scalp, skull and eyes changed predictions of every model, more
  for the leaked than the grouped model of each architecture. Behavioural
  only, one model each, and the ablated images are out of distribution.

Steps 3 and 4 need trainings: the planted-artefact and age models
(`src/paper4_train.py`, written, not run) and retrains of the grouped
model, without which no **[pilot]** margin can be set from retraining
noise.

## 9. Open decisions

- Scope: the core set (216 runs, about 15 GPU-hours) first. Full 5 × 5 for
  every condition (about 39 GPU-hours, estimated in the second check) only
  if the pilot shows the core set lacks power.

- Whether LF and MF (full-cohort leaked conditions, about 9 GPU-hours) are
  in.
- Whether to add a blinded reader test (a reader shown pairs of maps guesses
  which came from a leaked model).
- Whether to run the short Paper 2 extraction on how studies evaluated
  explanations.
- The ViT Grad-CAM variant is not standard; it could instead be reported
  only with the transformer-specific method.
