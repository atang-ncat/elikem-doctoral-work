# Non-imaging baselines

Folds: `data/folds/folds.csv` sha256 `5bdc3d92d1009a64…`. Cells: mean ± SD over CV repeats [95% bootstrap CI over subjects].

## 3class, full cohort (n = 345 subjects)

| model | balanced_acc | macro_f1 | recall_ND | recall_VMD | recall_MD |
|---|---|---|---|---|---|
| majority | 0.333 ± 0.000 [0.333, 0.333] | 0.290 ± 0.000 [0.281, 0.299] | 1.000 ± 0.000 [1.000, 1.000] | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] |
| lr_age | 0.588 ± 0.009 [0.501, 0.672] | 0.491 ± 0.009 [0.435, 0.547] | 0.717 ± 0.007 [0.662, 0.770] | 0.428 ± 0.026 [0.305, 0.549] | 0.619 ± 0.000 [0.400, 0.833] |
| lr_age_vol | 0.639 ± 0.012 [0.555, 0.722] | 0.549 ± 0.007 [0.485, 0.613] | 0.771 ± 0.005 [0.717, 0.820] | 0.507 ± 0.020 [0.383, 0.628] | 0.638 ± 0.026 [0.436, 0.847] |

Confusion matrix, `lr_age_vol`, repeat-averaged predictions:

| index | pred_ND | pred_VMD | pred_MD |
|---|---|---|---|
| true_ND | 205 | 44 | 17 |
| true_VMD | 9 | 28 | 21 |
| true_MD | 0 | 8 | 13 |

## 3class, age60 cohort (n = 164 subjects)

| model | balanced_acc | macro_f1 | recall_ND | recall_VMD | recall_MD |
|---|---|---|---|---|---|
| majority | 0.333 ± 0.000 [0.333, 0.333] | 0.228 ± 0.000 [0.205, 0.248] | 1.000 ± 0.000 [1.000, 1.000] | 0.000 ± 0.000 [0.000, 0.000] | 0.000 ± 0.000 [0.000, 0.000] |
| lr_age | 0.357 ± 0.010 [0.279, 0.435] | 0.261 ± 0.011 [0.209, 0.314] | 0.158 ± 0.070 [0.117, 0.205] | 0.293 ± 0.090 [0.208, 0.374] | 0.619 ± 0.000 [0.400, 0.826] |
| lr_age_vol | 0.513 ± 0.026 [0.421, 0.596] | 0.464 ± 0.025 [0.384, 0.537] | 0.649 ± 0.023 [0.548, 0.743] | 0.290 ± 0.033 [0.187, 0.394] | 0.600 ± 0.043 [0.383, 0.800] |

Confusion matrix, `lr_age_vol`, repeat-averaged predictions:

| index | pred_ND | pred_VMD | pred_MD |
|---|---|---|---|
| true_ND | 57 | 12 | 16 |
| true_VMD | 22 | 16 | 20 |
| true_MD | 4 | 4 | 13 |

## binary, full cohort (n = 347 subjects)

| model | balanced_acc | macro_f1 | auc | recall_CDR0 | recall_CDR>=0.5 |
|---|---|---|---|---|---|
| majority | 0.500 ± 0.000 [0.500, 0.500] | 0.434 ± 0.000 [0.418, 0.447] | 0.500 ± 0.000 [0.500, 0.500] | 1.000 ± 0.000 [1.000, 1.000] | 0.000 ± 0.000 [0.000, 0.000] |
| lr_age | 0.825 ± 0.006 [0.788, 0.860] | 0.735 ± 0.006 [0.689, 0.783] | 0.840 ± 0.006 [0.799, 0.876] | 0.709 ± 0.011 [0.657, 0.761] | 0.941 ± 0.016 [0.889, 0.983] |
| lr_age_vol | 0.846 ± 0.019 [0.811, 0.879] | 0.773 ± 0.010 [0.729, 0.818] | 0.888 ± 0.003 [0.854, 0.919] | 0.769 ± 0.011 [0.720, 0.817] | 0.923 ± 0.045 [0.874, 0.969] |

Confusion matrix, `lr_age_vol`, repeat-averaged predictions:

| index | pred_CDR0 | pred_CDR>=0.5 |
|---|---|---|
| true_CDR0 | 206 | 60 |
| true_CDR>=0.5 | 8 | 73 |

## binary, age60 cohort (n = 166 subjects)

| model | balanced_acc | macro_f1 | auc | recall_CDR0 | recall_CDR>=0.5 |
|---|---|---|---|---|---|
| majority | 0.500 ± 0.000 [0.500, 0.500] | 0.339 ± 0.000 [0.303, 0.371] | 0.500 ± 0.000 [0.500, 0.500] | 1.000 ± 0.000 [1.000, 1.000] | 0.000 ± 0.000 [0.000, 0.000] |
| lr_age | 0.449 ± 0.047 [0.406, 0.492] | 0.448 ± 0.047 [0.404, 0.489] | 0.382 ± 0.063 [0.335, 0.426] | 0.419 ± 0.059 [0.363, 0.474] | 0.479 ± 0.042 [0.415, 0.543] |
| lr_age_vol | 0.679 ± 0.009 [0.608, 0.746] | 0.679 ± 0.009 [0.607, 0.745] | 0.724 ± 0.016 [0.645, 0.799] | 0.696 ± 0.017 [0.595, 0.784] | 0.662 ± 0.007 [0.559, 0.758] |

Confusion matrix, `lr_age_vol`, repeat-averaged predictions:

| index | pred_CDR0 | pred_CDR>=0.5 |
|---|---|---|
| true_CDR0 | 59 | 26 |
| true_CDR>=0.5 | 28 | 53 |

## Moderate Dementia cases (3class models, one prediction per repeat)

| cohort | model | subject | pred |
|---|---|---|---|
| age60 | lr_age | OAS1_0308 | MD×5 |
| age60 | lr_age | OAS1_0351 | MD×5 |
| age60 | lr_age_vol | OAS1_0308 | MD×5 |
| age60 | lr_age_vol | OAS1_0351 | MD×5 |
| age60 | majority | OAS1_0308 | ND×5 |
| age60 | majority | OAS1_0351 | ND×5 |
| full | lr_age | OAS1_0308 | MD×5 |
| full | lr_age | OAS1_0351 | MD×5 |
| full | lr_age_vol | OAS1_0308 | MD×5 |
| full | lr_age_vol | OAS1_0351 | MD×5 |
| full | majority | OAS1_0308 | ND×5 |
| full | majority | OAS1_0351 | ND×5 |
