# Post hoc: age in each cohort (src/age_check.py)

## Age by class, age60 cohort (n = 166)

| class | n | mean ± SD | median [IQR] | range |
|---|---|---|---|---|
| ND | 85 | 76.4 ± 8.9 | 74 [70, 84] | 60–94 |
| VMD | 58 | 76.0 ± 7.0 | 77 [71, 81] | 62–90 |
| MD | 21 | 78.4 ± 7.9 | 78 [72, 84] | 65–96 |
| MOD | 2 | 82.0 ± 5.7 | 82 [80, 84] | 78–86 |

Kruskal-Wallis over ND, VMD, MD: H = 1.03, p = 0.599.

- VMD − ND: mean difference -0.4 years, Cohen's d = -0.05, Mann-Whitney p = 0.871
- MD − ND: mean difference +2.0 years, Cohen's d = +0.23, Mann-Whitney p = 0.432

## Age by class, full cohort (n = 347)

| class | n | mean ± SD | median [IQR] | range |
|---|---|---|---|---|
| ND | 266 | 45.8 ± 24.2 | 44 [22, 69] | 18–94 |
| VMD | 58 | 76.0 ± 7.0 | 77 [71, 81] | 62–90 |
| MD | 21 | 78.4 ± 7.9 | 78 [72, 84] | 65–96 |
| MOD | 2 | 82.0 ± 5.7 | 82 [80, 84] | 78–86 |

Kruskal-Wallis over ND, VMD, MD: H = 86.07, p = 2.05e-19.

- VMD − ND: mean difference +30.2 years, Cohen's d = +1.36, Mann-Whitney p = 7.55e-16
- MD − ND: mean difference +32.6 years, Cohen's d = +1.39, Mann-Whitney p = 4.65e-08

## Age alone as a score for CDR 0 vs ≥ 0.5

| cohort | AUC of age (no fitting) [95% CI] | lr_age, cross-validated (committed) |
|---|---|---|
| age60 | 0.513 [0.427, 0.609] | 0.382 [0.335, 0.426] |
| full | 0.844 [0.803, 0.882] | 0.840 [0.799, 0.876] |

A cross-validated logistic regression on a feature with no signal can fall below 0.5, because each training fold's slope is fitted against the held-out fold.

## Age and the binary score inside each class, age60 cohort

Spearman ρ between age and the repeat-mean P(CDR ≥ 0.5) (p).

| model | within CDR 0 | within CDR ≥ 0.5 |
|---|---|---|
| densenet121 | +0.22 (0.047) | +0.23 (0.038) |
| efficientnet_b0 | +0.09 (0.39) | +0.10 (0.36) |
| resnet18 | -0.02 (0.84) | +0.10 (0.36) |
| vit_b_16 | +0.25 (0.021) | +0.22 (0.052) |
| lr_age_vol | +0.23 (0.035) | -0.05 (0.65) |

## Age-matched subsample, age60 cohort

68 of 81 CDR ≥ 0.5 subjects matched to a CDR 0 subject within 2 years (mean age 76.1 vs 76.1; classes of the matched cases: VMD 49, MD 17, MOD 2). Existing out-of-fold predictions re-scored on these subjects; nothing retrained.

| model | binary AUC (repeat mean) | minus lr_age_vol [95% paired CI] |
|---|---|---|
| densenet121 | 0.635 | -0.067 [-0.145, +0.010] |
| efficientnet_b0 | 0.626 | -0.075 [-0.161, +0.009] |
| resnet18 | 0.630 | -0.072 [-0.155, +0.009] |
| vit_b_16 | 0.628 | -0.074 [-0.154, +0.005] |
| lr_age_vol | 0.702 |  |
| lr_age | 0.387 |  |

## Age and the binary score inside each class, full cohort

Spearman ρ between age and the repeat-mean P(CDR ≥ 0.5) (p).

| model | within CDR 0 | within CDR ≥ 0.5 |
|---|---|---|
| densenet121 | +0.75 (1.5e-49) | +0.39 (0.00036) |
| efficientnet_b0 | +0.76 (1.4e-51) | +0.24 (0.032) |
| resnet18 | +0.80 (2.1e-61) | +0.25 (0.023) |
| vit_b_16 | +0.83 (6.8e-68) | +0.31 (0.0043) |
| lr_age_vol | +0.91 (7.9e-101) | +0.59 (6.5e-09) |

## Age-matched subsample, full cohort

68 of 81 CDR ≥ 0.5 subjects matched to a CDR 0 subject within 2 years (mean age 76.1 vs 76.1; classes of the matched cases: VMD 49, MD 17, MOD 2). Existing out-of-fold predictions re-scored on these subjects; nothing retrained.

| model | binary AUC (repeat mean) | minus lr_age_vol [95% paired CI] |
|---|---|---|
| densenet121 | 0.653 | +0.023 [-0.039, +0.092] |
| efficientnet_b0 | 0.696 | +0.066 [+0.005, +0.133] |
| resnet18 | 0.628 | -0.002 [-0.079, +0.081] |
| vit_b_16 | 0.657 | +0.027 [-0.037, +0.092] |
| lr_age_vol | 0.630 |  |
| lr_age | 0.476 |  |
