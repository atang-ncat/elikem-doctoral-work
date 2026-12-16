# Paper 4 analysis plan

Status: final draft, 2026-12-10, with the pilot decisions written in
(sections 8 and 9). It is fixed with the git tag `prereg-paper4` before any
main run.
Values set from the pilot are marked *(pilot)*. Anything added after the tag
is labelled post hoc.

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
| G' | subject-grouped, other retrains | age >= 60 | repeats 1 to 4 (20); fold 0 with 4 new seeds (20261212 to 20261215; the pilot's 20261210 and 20261211 are not reused) |
| L | leaked (image-level split) | age >= 60 | repeat 0, 5 folds |
| M | leaked_matched (leaked split, grouped recipe) | age >= 60 | repeat 0, 5 folds |
| P | grouped + planted artefact, full strength (positive control) | age >= 60 | repeat 0, 5 folds |
| Pp | grouped + planted artefact, partial strength | age >= 60 | repeat 0, 5 folds |
| GF | subject-grouped | full | repeat 0, 5 folds |
| A | age-only: regressor of age, non-demented subjects only | full | repeat 0, 5 folds |
| LF, MF | leaked, leaked_matched, full cohort | full | not run (decided 2026-12-10) |

Planted artefact (`src/paper4_train.py --condition artefact`): a small
bright square at a fixed position outside the head, added after
augmentation to training and inner-validation images, to dementia-class
images with a high probability and to non-demented images with a low one:
10 × 10 px at rows 6 to 15, columns 6 to 15 of the 224 px image, +2.5 in
normalised units. Two strengths *(pilot)*, so the positive control is a
graded series rather than one extreme model:

- P, full: probability 0.90 for CDR >= 0.5 and 0.05 for CDR 0; checkpoint
  chosen on inner-validation images marked as in training (`--select
  marked`). In the pilot these models used the mark and almost nothing else.
- Pp, partial: probability 0.70 and 0.30; checkpoint chosen on the same
  inner-validation images without the mark (`--select clean`). In the pilot
  these models used the mark partly and the brain partly, as a leak would.

Reliance is measured behaviourally for every P and Pp model: the share of
non-demented test images predicted CDR >= 0.5 with the mark added vs
without (after Adebayo et al. 2022); balanced accuracy with the mark on all
test images vs on none; and, per audit image, the drop in predicted-class
probability when only the 16 × 16 patch over the mark is set to the
background value (the occlusion mark drop).

Age-only model A (decided 2026-12-09): a regressor of chronological age,
the usual brain-age model, trained on the non-demented subjects of the full
cohort only, so it sees no dementia participant. Same architectures and
grouped folds; the classification head is replaced by one output
(standardised age, smooth L1 loss; the loss is a pilot default). Its maps
explain the predicted age. Because its target differs from the disease
models' class logit, H2 compares maps after normalisation (sum to 1), and
its accuracy is reported as mean absolute error in years.

Check on retraining: each retrained run's metrics are compared with Paper 1's
logged run; agreement is reported. The pilot's 1-fold models (P, Pp, A, GF,
two G' seeds, `reports/paper4/pilot2/`) set parameters only and are not
part of the main analysis.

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

P and Pp are explained on each image twice, clean and with the mark
added; G is also explained on the marked images. This gives the three
conditions of Adebayo et al. (2022): a known shortcut present (P or Pp,
marked), an unknown shortcut (P or Pp, clean) and a false alarm (G,
marked).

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
   pilot.) The ViT version is not a standard Grad-CAM: it is reported as a
   labelled variant, and rollout (method 5) is the primary ViT method.
2. **Integrated Gradients:** baseline = zero input (the background value
   after normalisation), 64 steps. Kept, though it fails the randomisation
   check in the pilot (its maps follow the input image), as a flagged
   example: it lights up a bright mark whether or not a model uses it.
3. **SmoothGrad:** as in the Paper 1 pilot (16 noisy copies, sigma 15% of
   the input range), absolute gradient.
4. **LRP** (ResNet18 and DenseNet121): zennit EpsilonGammaBox (epsilon for
   dense layers, gamma for convolutions, box rule at the input); ResNet
   canonizer for ResNet18, no canonizer for DenseNet121 (its batch norms
   precede the convolutions). Not used for EfficientNet-B0: in the pilot
   relevance was not conserved and random-weight maps were zero; reported
   as not usable.
5. **Transformer-specific** (ViT-B/16): gradient-weighted attention rollout
   (Chefer et al. 2021); AttnLRP as a sensitivity analysis.
6. **CRP** (CNNs, exploratory): concept-level relevance of the top channels
   in the last stage; reported descriptively.
7. **Occlusion** (all architectures; reference for reliance): a 16 × 16 px
   patch, stride 8, set to the background value; the map is the mean drop
   in predicted-class probability over the patches covering a pixel,
   clamped at 0. It measures dependence directly, so the other methods are
   judged against it. Run on the faithfulness subset (96 audit images per
   fold), because it needs 730 forward passes per image.

Sanity check for every method and architecture: maps from the same network
with random weights (as in the pilot); a method whose trained maps correlate
with its random maps above Spearman 0.80 (median per image) is reported but
flagged *(pilot, `reports/paper4/pilot/summary.md`: Integrated Gradients
0.93 to 0.95 on every architecture and LRP on ResNet18 0.85 to 0.87 are
above; every other method and model is 0.70 or below)*.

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

**Mark**, per map of P, Pp and G on marked images: share of the map on the
10 × 10 mark, enrichment (share / the mark's area share, 0.0020), and the
share of mark pixels among the top 1% of the map.

**Stability**, per image: Spearman correlation of maps pooled to 56 × 56,
and overlap (IoU) of the top 10% of pixels, between pairs of models.

**Complexity** (secondary): entropy of the normalised map.

**Detection score** (main, after Cardozo et al. 2022): for each method and
architecture, a logistic regression on maps pooled to 28 × 28 learns to tell
which condition produced a map. Cross-validation leaves one fold-model of
each condition out, and keeps a subject's images together, so the score has
to generalise to unseen retrains and unseen people. Score = AUROC. The
pilot showed why the model-level split is required: with one model per
condition and only subjects held out, a classifier on maps told two
same-recipe retrains apart with median AUROC 0.96 *(pilot)*, so such a
score only says the models differ.
Contrasts:

- D(L, G): leaked vs grouped;
- D(M, G): the split alone;
- D(G', G): retraining noise, the null any difference must beat;
- D(P, G), D(Pp, G): planted artefact, full and partial.

## 6. Hypotheses (directional)

**H0 (positive control, graded).** Maps that track reliance find the mark
in proportion to how much the model uses it.
- H0a (precondition): reliance is ordered P > Pp > G in each architecture
  (occlusion mark drop, paired bootstrap over subjects). If P does not rely
  on the mark more than G, H1 is reported as uninterpretable for that
  architecture.
- H0b: occlusion's mark enrichment on marked images is ordered P > Pp > G
  in each architecture.
- H0c (per method): a method passes the full control if its mark enrichment
  for P exceeds G's, and the partial control if Pp's exceeds G's
  (one-sided, paired bootstrap over subjects, Holm across methods).
  Expected from the pilot: Grad-CAM fails both on the CNNs.

**H1 (main, leakage).** Explanation maps do not reveal participant leakage
beyond retraining noise.
- H1a: for each method, D(L, G) − D(G', G) lies within ± 0.10 AUROC
  (equivalence, 90% CI). This margin is a fixed choice, not estimated: the
  pilot had one model per condition, so the model-level score could not be
  measured.
- H1b: the readable location measures (rim, background, in-brain share)
  differ between L and G by less than ± 0.05 (equivalence) *(pilot)*, and
  the sign of any difference is not consistent across architectures.
- H1c: the gap between D(P, G) and D(L, G) is positive for every method
  that passes H0c: the methods find a planted, local shortcut but not
  leakage. The same gap with Pp is reported.
H1 is refuted, and that is reported as the main finding, if the lower bound
of D(L, G) − D(G', G) exceeds the margin for any method.

**H2 (age).** The plausibility check cannot separate disease from ageing.
- H2a: the age-only model A has hippocampal and ventricular enrichment no
  lower than the disease model GF on the same images (non-inferiority,
  margins 0.15 for the hippocampus and 0.30 for the lateral ventricles
  *(pilot)*).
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

**H5 (secondary, readers; dropped after the tag, see section 10).** People shown the maps cannot tell a leaked
model from a grouped one, but can tell the planted-artefact model when the
map tracks reliance (section 7a).
- H5a: pooled reader accuracy on leaked-vs-grouped pairs lies within
  0.50 ± 0.15 (equivalence, 90% exact binomial CI).
- H5b: pooled reader accuracy on planted-vs-grouped pairs shown with
  occlusion maps is above 0.50 (one-sided exact binomial test).

## 7. Statistics

- Unit of inference: the subject. Image measures are averaged per subject
  and condition; differences use a paired bootstrap over subjects (2000
  resamples), as in Paper 1.
- Detection scores: confidence intervals by bootstrap over subjects of the
  held-out predictions; a permutation null that reassigns condition labels
  among fold-models (252 permutations per contrast with 5 + 5 models).
- Equivalence and non-inferiority: the 90% CI must lie inside the margin.
- Margins from the pilot: the retraining spread of a measure (largest
  |subject-mean difference| among three same-recipe models of one fold,
  bootstrap 95th percentile), median over architectures and methods,
  rounded to the nearest 0.05 (`reports/paper4/pilot2/summary.md`): 0.041,
  0.033 and 0.040 for background, rim and in-brain share give ± 0.05;
  0.151 and 0.288 for hippocampal and ventricular enrichment give 0.15 and
  0.30.
- Multiplicity: Holm within each hypothesis family across methods (and
  architectures where a hypothesis is stated per architecture).
- Effect sizes and intervals reported for every cell, not only p-values.
- Anything not listed here is post hoc and labelled so.

## 7a. Reader test (secondary; dropped after the tag, see section 10)

Two readers from the group who have not seen the pilot or main maps, named
in the paper, each do the same 60 trials without time limit. A trial shows
one audit image twice, side by side, each overlaid with a map, in random
left/right order; the reader is told that one map comes from a model that
scores by a shortcut and picks which. No feedback is given.

- 40 leaked-vs-grouped trials: L and G of the same fold; 20 with Grad-CAM
  and 20 with SmoothGrad, 5 per architecture for each.
- 20 planted-vs-grouped trials on marked images: P and G of the same fold;
  10 with Grad-CAM and 10 with occlusion, spread over architectures.

Images: one per subject, drawn from the audit set with a fixed seed;
trial order shuffled per reader. Scored by script; analysed as in H5,
per reader and pooled, with agreement between readers (Cohen's kappa).

## 7b. Literature extraction (descriptive)

From Paper 2's 100 extracted studies
(`papers/02-evaluation-review/search/labels/extraction.csv`), each full
text is read again for: whether explanation maps are shown (y/n); the
methods; how maps were evaluated (none, qualitative against anatomy,
quantitative overlap with regions, sanity check, perturbation or
faithfulness test, reader study); and whether a shortcut is discussed.
Cross-tabulated with `E17_leakage_risk`. One extractor (this project's
assistant session), with a second reader checking a random 20% sample;
disagreements are reported. Descriptive only, no hypothesis; new columns
go in a Paper 4 file, and Paper 2's files are not changed.

## 8. Pilot (before the tag, no main runs)

On the 8 existing models in `runs/attribution/` (repeat 0, fold 0,
age >= 60, grouped and leaked), plus a 1-fold trial of the planted artefact
and of the age-only model:

1. implement all methods and measures; time them per image and model;
2. run the random-weight sanity check per method;
3. check the planted artefact is learned (behavioural test) and adjust its
   strength;
4. set the margins from retraining noise where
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

**Status, 2026-12-10.** Steps 3 and 4 done with 1-fold pilot trainings
(repeat 0, fold 0; `reports/paper4/pilot2/`, `reports/paper4/markcheck/`):
planted artefact at two strengths and two checkpoint rules, the age
regressor, two grouped retrains with new seeds per architecture, and GF
with weights saved. What it changed in this plan:

- Planted artefact. With the starting values and a checkpoint chosen on
  marked validation images, every model used the mark and nothing else
  (99 to 100% of non-demented test images called a case with the mark,
  0 to 7% without), from epoch 0 or 1. With the checkpoint chosen on clean
  validation images the models trained longer and used the mark partly.
  Hence the two strengths P and Pp (section 2).
- Methods and the mark. Occlusion found the mark in proportion to reliance
  (enrichment 16 to 56 for the epoch-0 models, 0.8 to 16 for the
  clean-checkpoint models, about 0.5 for G). Grad-CAM, at 7 × 7 and at
  14 × 14, stayed at about 0 to 5 on the CNNs at every strength. Hence
  occlusion as method 7 and the graded H0.
- Detection score. Same-recipe retrains are told apart from maps with
  median AUROC 0.96 when only subjects are held out (section 5).
- Margins. Set from the retraining spread (section 7).
- Age regressor. Mean absolute error 6.6 to 6.8 years on 54 non-demented
  test subjects (r 0.93 to 0.94). Against GF on the audit images, its
  enrichment was non-inferior at the margins above in 12 of 15
  method-architecture cells for the hippocampus and 15 of 15 for the
  lateral ventricles (one fold, pilot only). GF and G had similar
  enrichment, so H2b may not hold; it stays as stated.
- GF reproduction. Three of four GF retrains matched Paper 1's logged run
  exactly (balanced accuracy and epochs); EfficientNet-B0 did not (0.49 vs
  0.35, 13 vs 12 epochs), from GPU nondeterminism. The check on retraining
  (section 2) reports this for every run.

## 9. Open decisions

Decided 2026-12-10, after the pilot: the margins above; the graded H0;
occlusion added; the planted artefact at two strengths; Integrated
Gradients kept and flagged; LRP for ResNet18 and DenseNet121 only.

Decided 2026-12-10, before the tag:

- Scope: the core set only (236 runs, about 16 GPU-hours,
  `reports/paper4/budget.md`). Full 5 × 5 for every condition is not run.
- LF and MF (full-cohort leaked conditions) are not run: they add about 9
  GPU-hours and no new question.
- A blinded reader test is added (H5, section 7a).
- The short Paper 2 extraction is added (section 7b).
- The ViT Grad-CAM variant is kept and labelled; rollout is the primary ViT
  method.

Nothing is open. Changes after the tag `prereg-paper4` are listed in a
deviations section of the paper and labelled post hoc.

## 10. Deviations after the tag

- 2026-12-11: the reader test (H5, section 7a) is dropped before any
  trial was built or shown, by decision of the project lead. No maps
  had been produced from the main runs at that point. The paper reports
  H5 as planned and not run. (Corrected 2026-12-16: this entry first gave
  "no readers were available" as the reason; no reason had been stated.)
- 2026-12-14: detection score of the retraining null. The four grouped
  repeats spread each outer fold over all five of their fold models, so
  the planned split (leave one fold-model of each condition out) leaves no
  G' maps to train on. D(G', G) therefore uses a crossed split: the test
  set is the images of outer fold f whose repeat-r fold is k, and training
  uses neither fold f nor fold k. H1a compares it with D(L, G) under the
  same crossed split; the planned split is reported for D(L, G) too.
  Chosen after the first version failed to run and before any detection
  score had been seen.
- 2026-12-14: the confidence intervals of the detection scores resample
  subjects, as planned, and so do not carry variation between models. The
  planned permutation null over fold-models is reported next to H1a.
- 2026-12-16: LRP on EfficientNet-B0. The map script computed it although
  section 4 excludes it, and the first analysis (2026-12-14) counted it.
  It is now excluded from every analysis, after those results were seen.
- 2026-12-16: not computed: AttnLRP (sensitivity), CRP (exploratory) and
  maps for the true class as target (sensitivity).
- 2026-12-16: literature extraction (section 7b). Passages were located by
  term search in the full text and read in context; papers were not read
  again from start to end, and figures were judged from captions and text
  (`extraction/README.md`). The second reader's 20% sample is prepared but
  not done.
- 2026-12-16, post hoc, after all H0 to H4 results were seen: D(M, G) is
  compared with the retraining null by the rule of H1a
  (`src/paper4_posthoc.py`, `reports/paper4/analysis/posthoc_matched.csv`).
  The plan reports D(M, G) but sets no test for it. M uses the plain split,
  the null the crossed one.
- 2026-12-16, post hoc: the H1a comparison is repeated with a two-level
  bootstrap over outer folds (with their networks) and participants, from the
  stored scores (`src/paper4_posthoc_models.py`,
  `reports/paper4/analysis/posthoc_models.csv`). Detectors are not refitted;
  five folds make it a rough check.
