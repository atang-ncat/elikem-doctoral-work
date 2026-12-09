# Post hoc: leaked split with the grouped training recipe (src/matched.py)

Cohort age60. Subject-level metrics from slice logits pooled over the 5 folds of each repeat (as in Table 6). Differences: repeat-mean metric, 95% paired subject-level bootstrap CI (2000 resamples); * = CI excludes zero.

## resnet18

| protocol | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| leaked | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| leaked_matched | 0.997 ± 0.003 | 0.942 ± 0.034 | 0.921 ± 0.082 |
| grouped | 0.653 ± 0.021 | 0.441 ± 0.029 | 0.414 ± 0.106 |

| difference | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| leaked − grouped | +0.347 [+0.292, +0.403] * | +0.559 [+0.507, +0.607] * | +0.586 [+0.512, +0.661] * |
| leaked_matched − grouped | +0.344 [+0.289, +0.398] * | +0.500 [+0.450, +0.546] * | +0.507 [+0.432, +0.580] * |
| leaked − leaked_matched | +0.003 [+0.001, +0.006] * | +0.058 [+0.036, +0.084] * | +0.079 [+0.042, +0.123] * |

Share of the Table 6 gap that remains with the recipe matched: binary_auc 99%, 3class_balanced_acc 90%, 3class_recall_VMD 86%.

Per run (one fold's model, 25 runs per protocol): mean 3-class balanced accuracy (min–max), mean binary AUC, median epochs, share of test subjects with training images, median training minutes.

| protocol | 3class balanced_acc | binary auc | epochs | test subjects in train | minutes |
|---|---|---|---|---|---|
| leaked | 0.999 (0.994–1.000) | 1.000 | 11 | 99% | 2.1 |
| leaked_matched | 0.810 (0.605–0.928) | 0.927 | 7 | 84% | 0.2 |
| grouped | 0.441 (0.327–0.615) | 0.688 | 9 | 0% | 0.5 |

## vit_b_16

| protocol | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| leaked | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| leaked_matched | 0.996 ± 0.006 | 0.972 ± 0.017 | 0.962 ± 0.037 |
| grouped | 0.649 ± 0.009 | 0.450 ± 0.027 | 0.383 ± 0.079 |

| difference | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| leaked − grouped | +0.351 [+0.293, +0.414] * | +0.550 [+0.501, +0.598] * | +0.617 [+0.537, +0.697] * |
| leaked_matched − grouped | +0.347 [+0.290, +0.408] * | +0.521 [+0.473, +0.568] * | +0.579 [+0.502, +0.655] * |
| leaked − leaked_matched | +0.004 [+0.001, +0.008] * | +0.028 [+0.015, +0.044] * | +0.038 [+0.016, +0.063] * |

Share of the Table 6 gap that remains with the recipe matched: binary_auc 99%, 3class_balanced_acc 95%, 3class_recall_VMD 94%.

Per run (one fold's model, 25 runs per protocol): mean 3-class balanced accuracy (min–max), mean binary AUC, median epochs, share of test subjects with training images, median training minutes.

| protocol | 3class balanced_acc | binary auc | epochs | test subjects in train | minutes |
|---|---|---|---|---|---|
| leaked | 1.000 (0.996–1.000) | 1.000 | 9 | 99% | 17.5 |
| leaked_matched | 0.821 (0.535–0.951) | 0.926 | 9 | 84% | 2.6 |
| grouped | 0.446 (0.275–0.624) | 0.693 | 9 | 0% | 5.7 |
