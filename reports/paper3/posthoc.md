# Paper 3: post hoc additions (design.md §9.1)

Recorded 2026-11-06 before any of these was run; every result here is post hoc. Paired subject bootstrap, 2000 resamples, each scored on every CV repeat.

## A1: zero-shot age control (young < 40 vs older ≥ 60, full cohort)

Pre-specified: the control works if the CI lies above 0.5.

| model | subjects | n young / older | AUC of P(older) [95% CI] |
|---|---|---|---|
| clip | all | 125 / 166 | 0.381 [0.316, 0.451] |
| clip | Non-Demented | 125 / 85 | 0.393 [0.318, 0.468] |
| biomedclip | all | 125 / 166 | 0.278 [0.222, 0.339] |
| biomedclip | Non-Demented | 125 / 85 | 0.306 [0.231, 0.381] |
| llavamed | all | 125 / 166 | 0.609 [0.542, 0.676] |
| llavamed | Non-Demented | 125 / 85 | 0.566 [0.491, 0.643] |

LLaVA-Med age control: share of slices answered 'older' 0.257.

## A5: macro one-vs-rest AUC, three classes (age60 cohort)

| model | macro AUC [95% CI] | minus baseline [95% CI] |
|---|---|---|
| baseline | 0.682 [0.618, 0.739] | |
| ft densenet121 | 0.661 [0.609, 0.708] | |
| ft efficientnet_b0 | 0.643 [0.595, 0.691] | |
| ft resnet18 | 0.644 [0.599, 0.690] | |
| ft vit_b_16 | 0.642 [0.588, 0.693] | |
| P resnet18 | 0.659 [0.598, 0.718] | -0.023 [-0.095, +0.049] |
| P vit_b_16 | 0.664 [0.602, 0.721] | -0.018 [-0.094, +0.055] |
| P clip | 0.603 [0.540, 0.661] | -0.079 [-0.160, +0.001] |
| P biomedclip | 0.681 [0.619, 0.737] | -0.002 [-0.078, +0.072] |
| P dinov2 | 0.685 [0.624, 0.743] | +0.002 [-0.071, +0.077] |
| P pixels_56 | 0.522 [0.474, 0.573] | -0.160 [-0.231, -0.089] |
| PB resnet18 | 0.666 [0.601, 0.725] | -0.017 [-0.067, +0.037] |
| PB vit_b_16 | 0.661 [0.601, 0.716] | -0.021 [-0.075, +0.033] |
| PB clip | 0.670 [0.611, 0.723] | -0.012 [-0.063, +0.036] |
| PB biomedclip | 0.693 [0.634, 0.746] | +0.011 [-0.045, +0.064] |
| PB dinov2 | 0.678 [0.619, 0.731] | -0.004 [-0.060, +0.051] |
| PB pixels_56 | 0.654 [0.595, 0.710] | -0.029 [-0.066, +0.008] |

Q2 in macro AUC (P probe minus fine-tuned), age60:

| P probe | densenet121 | efficientnet_b0 | resnet18 | vit_b_16 |
|---|---|---|---|---|
| P resnet18 | -0.002 [-0.053, +0.050] | +0.016 [-0.043, +0.075] | +0.015 [-0.040, +0.070] | +0.017 [-0.034, +0.067] |
| P vit_b_16 | +0.004 [-0.045, +0.052] | +0.021 [-0.036, +0.078] | +0.021 [-0.034, +0.072] | +0.023 [-0.025, +0.067] |
| P clip | -0.058 [-0.117, -0.001] | -0.040 [-0.105, +0.019] | -0.041 [-0.102, +0.016] | -0.039 [-0.100, +0.022] |
| P biomedclip | +0.020 [-0.026, +0.067] | +0.037 [-0.014, +0.091] | +0.037 [-0.018, +0.091] | +0.039 [-0.012, +0.088] |
| P dinov2 | +0.024 [-0.026, +0.075] | +0.041 [-0.013, +0.094] | +0.041 [-0.014, +0.097] | +0.043 [-0.009, +0.094] |
| P pixels_56 | -0.138 [-0.193, -0.080] | -0.121 [-0.174, -0.065] | -0.122 [-0.178, -0.065] | -0.120 [-0.171, -0.068] |

## A2: scan-level split R beside S and L (age60 cohort)

| comparison | metric | first | second | difference [95% CI] |
|---|---|---|---|---|
| R resnet18 − S resnet18 | binary auc | 0.963 | 0.710 | +0.253 [+0.198, +0.310] |
| L resnet18 − R resnet18 | binary auc | 0.987 | 0.963 | +0.024 [+0.011, +0.040] |
| R resnet18 − S resnet18 | 3class balanced_acc | 0.918 | 0.493 | +0.425 [+0.358, +0.494] |
| L resnet18 − R resnet18 | 3class balanced_acc | 0.965 | 0.918 | +0.048 [+0.026, +0.072] |
| R vit_b_16 − S vit_b_16 | binary auc | 0.980 | 0.687 | +0.292 [+0.226, +0.359] |
| L vit_b_16 − R vit_b_16 | binary auc | 0.996 | 0.980 | +0.017 [+0.007, +0.031] |
| R vit_b_16 − S vit_b_16 | 3class balanced_acc | 0.939 | 0.490 | +0.449 [+0.386, +0.511] |
| L vit_b_16 − R vit_b_16 | 3class balanced_acc | 0.981 | 0.939 | +0.041 [+0.022, +0.065] |
| R clip − S clip | binary auc | 0.903 | 0.670 | +0.233 [+0.182, +0.286] |
| L clip − R clip | binary auc | 0.947 | 0.903 | +0.045 [+0.029, +0.062] |
| R clip − S clip | 3class balanced_acc | 0.832 | 0.487 | +0.346 [+0.278, +0.415] |
| L clip − R clip | 3class balanced_acc | 0.904 | 0.832 | +0.072 [+0.040, +0.109] |
| R biomedclip − S biomedclip | binary auc | 0.875 | 0.671 | +0.203 [+0.164, +0.245] |
| L biomedclip − R biomedclip | binary auc | 0.913 | 0.875 | +0.039 [+0.026, +0.052] |
| R biomedclip − S biomedclip | 3class balanced_acc | 0.808 | 0.507 | +0.301 [+0.238, +0.366] |
| L biomedclip − R biomedclip | 3class balanced_acc | 0.869 | 0.808 | +0.061 [+0.032, +0.099] |
| R dinov2 − S dinov2 | binary auc | 0.991 | 0.685 | +0.305 [+0.232, +0.380] |
| L dinov2 − R dinov2 | binary auc | 0.999 | 0.991 | +0.009 [+0.002, +0.018] |
| R dinov2 − S dinov2 | 3class balanced_acc | 0.956 | 0.541 | +0.415 [+0.338, +0.489] |
| L dinov2 − R dinov2 | 3class balanced_acc | 0.990 | 0.956 | +0.034 [+0.014, +0.058] |

Slice accuracy (mean over folds):

| encoder | S | R | L |
|---|---|---|---|
| resnet18 | 0.458 | 0.642 | 0.685 |
| vit_b_16 | 0.463 | 0.712 | 0.759 |
| clip | 0.446 | 0.605 | 0.649 |
| biomedclip | 0.443 | 0.591 | 0.628 |
| dinov2 | 0.478 | 0.722 | 0.769 |

## A5: macro one-vs-rest AUC, three classes (full cohort)

| model | macro AUC [95% CI] | minus baseline [95% CI] |
|---|---|---|
| baseline | 0.869 [0.839, 0.898] | |
| ft densenet121 | 0.796 [0.759, 0.834] | |
| ft efficientnet_b0 | 0.832 [0.796, 0.865] | |
| ft resnet18 | 0.814 [0.780, 0.847] | |
| ft vit_b_16 | 0.858 [0.829, 0.886] | |
| P resnet18 | 0.833 [0.797, 0.868] | -0.036 [-0.071, -0.003] |
| P vit_b_16 | 0.839 [0.801, 0.876] | -0.030 [-0.068, +0.009] |
| P clip | 0.819 [0.783, 0.852] | -0.050 [-0.088, -0.013] |
| P biomedclip | 0.855 [0.818, 0.889] | -0.014 [-0.051, +0.023] |
| P dinov2 | 0.858 [0.823, 0.891] | -0.011 [-0.046, +0.026] |
| P pixels_56 | 0.709 [0.666, 0.754] | -0.160 [-0.202, -0.118] |
| PB resnet18 | 0.838 [0.805, 0.870] | -0.031 [-0.058, -0.006] |
| PB vit_b_16 | 0.839 [0.805, 0.873] | -0.030 [-0.056, -0.003] |
| PB clip | 0.856 [0.823, 0.886] | -0.013 [-0.036, +0.008] |
| PB biomedclip | 0.844 [0.810, 0.876] | -0.025 [-0.055, +0.005] |
| PB dinov2 | 0.851 [0.816, 0.884] | -0.018 [-0.050, +0.011] |
| PB pixels_56 | 0.845 [0.810, 0.879] | -0.024 [-0.051, +0.003] |

Q2 in macro AUC (P probe minus fine-tuned), full:

| P probe | densenet121 | efficientnet_b0 | resnet18 | vit_b_16 |
|---|---|---|---|---|
| P resnet18 | +0.036 [+0.003, +0.070] | +0.001 [-0.032, +0.032] | +0.018 [-0.010, +0.047] | -0.025 [-0.049, -0.001] |
| P vit_b_16 | +0.043 [+0.013, +0.074] | +0.007 [-0.027, +0.042] | +0.025 [-0.003, +0.055] | -0.018 [-0.044, +0.006] |
| P clip | +0.022 [-0.018, +0.060] | -0.013 [-0.049, +0.024] | +0.004 [-0.033, +0.040] | -0.039 [-0.070, -0.007] |
| P biomedclip | +0.059 [+0.026, +0.092] | +0.023 [-0.009, +0.054] | +0.041 [+0.011, +0.072] | -0.003 [-0.030, +0.026] |
| P dinov2 | +0.062 [+0.031, +0.093] | +0.026 [-0.004, +0.060] | +0.044 [+0.017, +0.074] | +0.001 [-0.023, +0.025] |
| P pixels_56 | -0.087 [-0.132, -0.043] | -0.123 [-0.163, -0.083] | -0.105 [-0.145, -0.065] | -0.148 [-0.185, -0.110] |

## A2: scan-level split R beside S and L (full cohort)

| comparison | metric | first | second | difference [95% CI] |
|---|---|---|---|---|
| R resnet18 − S resnet18 | binary auc | 0.968 | 0.900 | +0.068 [+0.048, +0.088] |
| L resnet18 − R resnet18 | binary auc | 0.978 | 0.968 | +0.010 [+0.006, +0.014] |
| R resnet18 − S resnet18 | 3class balanced_acc | 0.924 | 0.651 | +0.272 [+0.198, +0.343] |
| L resnet18 − R resnet18 | 3class balanced_acc | 0.936 | 0.924 | +0.012 [+0.003, +0.023] |
| R vit_b_16 − S vit_b_16 | binary auc | 0.983 | 0.900 | +0.083 [+0.059, +0.108] |
| L vit_b_16 − R vit_b_16 | binary auc | 0.991 | 0.983 | +0.009 [+0.004, +0.014] |
| R vit_b_16 − S vit_b_16 | 3class balanced_acc | 0.948 | 0.620 | +0.328 [+0.256, +0.394] |
| L vit_b_16 − R vit_b_16 | 3class balanced_acc | 0.967 | 0.948 | +0.019 [+0.007, +0.036] |
| R clip − S clip | binary auc | 0.947 | 0.887 | +0.059 [+0.044, +0.075] |
| L clip − R clip | binary auc | 0.960 | 0.947 | +0.013 [+0.009, +0.018] |
| R clip − S clip | 3class balanced_acc | 0.893 | 0.593 | +0.301 [+0.234, +0.365] |
| L clip − R clip | 3class balanced_acc | 0.935 | 0.893 | +0.042 [+0.019, +0.070] |
| R biomedclip − S biomedclip | binary auc | 0.940 | 0.895 | +0.045 [+0.033, +0.058] |
| L biomedclip − R biomedclip | binary auc | 0.949 | 0.940 | +0.010 [+0.006, +0.013] |
| R biomedclip − S biomedclip | 3class balanced_acc | 0.860 | 0.639 | +0.221 [+0.160, +0.281] |
| L biomedclip − R biomedclip | 3class balanced_acc | 0.889 | 0.860 | +0.030 [+0.004, +0.063] |
| R dinov2 − S dinov2 | binary auc | 0.988 | 0.897 | +0.090 [+0.065, +0.117] |
| L dinov2 − R dinov2 | binary auc | 0.996 | 0.988 | +0.008 [+0.004, +0.013] |
| R dinov2 − S dinov2 | 3class balanced_acc | 0.954 | 0.662 | +0.292 [+0.218, +0.365] |
| L dinov2 − R dinov2 | 3class balanced_acc | 0.966 | 0.954 | +0.012 [+0.004, +0.022] |

Slice accuracy (mean over folds):

| encoder | S | R | L |
|---|---|---|---|
| resnet18 | 0.703 | 0.775 | 0.791 |
| vit_b_16 | 0.715 | 0.821 | 0.839 |
| clip | 0.686 | 0.758 | 0.775 |
| biomedclip | 0.697 | 0.751 | 0.764 |
| dinov2 | 0.715 | 0.824 | 0.842 |

## A3: raw-pixel probes (pixels_56) minus the baseline

| cohort | condition | task | metric | value [95% CI] | minus baseline [95% CI] |
|---|---|---|---|---|---|
| age60 | P | binary | auc | 0.552 [0.483, 0.623] | -0.172 [-0.260, -0.083] |
| age60 | P | binary | balanced_acc | 0.515 [0.479, 0.552] | -0.164 [-0.232, -0.095] |
| age60 | P | 3class | balanced_acc | 0.329 [0.281, 0.381] | -0.184 [-0.276, -0.094] |
| age60 | P | 3class | recall_VMD | 0.331 [0.253, 0.408] | +0.041 [-0.083, +0.156] |
| age60 | PB | binary | auc | 0.671 [0.595, 0.744] | -0.054 [-0.089, -0.017] |
| age60 | PB | binary | balanced_acc | 0.611 [0.552, 0.665] | -0.069 [-0.118, -0.016] |
| age60 | PB | 3class | balanced_acc | 0.490 [0.419, 0.559] | -0.023 [-0.071, +0.022] |
| age60 | PB | 3class | recall_VMD | 0.345 [0.262, 0.439] | +0.055 [-0.022, +0.132] |
| full | P | binary | auc | 0.769 [0.721, 0.814] | -0.119 [-0.161, -0.079] |
| full | P | binary | balanced_acc | 0.673 [0.641, 0.703] | -0.174 [-0.210, -0.139] |
| full | P | 3class | balanced_acc | 0.476 [0.423, 0.532] | -0.163 [-0.252, -0.078] |
| full | P | 3class | recall_VMD | 0.400 [0.302, 0.502] | -0.107 [-0.267, +0.055] |
| full | PB | binary | auc | 0.869 [0.830, 0.903] | -0.020 [-0.040, -0.003] |
| full | PB | binary | balanced_acc | 0.819 [0.786, 0.853] | -0.027 [-0.051, -0.002] |
| full | PB | 3class | balanced_acc | 0.626 [0.560, 0.686] | -0.013 [-0.086, +0.059] |
| full | PB | 3class | recall_VMD | 0.528 [0.423, 0.623] | +0.021 [-0.104, +0.145] |

## A4 (M3): brain volume in the features (Non-Demented, out-of-fold ridge R², mean ± SD over repeats)

| encoder | cohort | n | nWBV | nWBV, age partialled out | eTIV |
|---|---|---|---|---|---|
| resnet18 | full | 266 | 0.849 ± 0.006 | 0.277 ± 0.012 | 0.607 ± 0.025 |
| resnet18 | age60 | 85 | 0.572 ± 0.030 | 0.268 ± 0.054 | 0.571 ± 0.033 |
| vit_b_16 | full | 266 | 0.867 ± 0.004 | 0.321 ± 0.027 | 0.555 ± 0.010 |
| vit_b_16 | age60 | 85 | 0.624 ± 0.020 | 0.289 ± 0.041 | 0.293 ± 0.046 |
| clip | full | 266 | 0.854 ± 0.009 | 0.268 ± 0.016 | 0.564 ± 0.013 |
| clip | age60 | 85 | 0.511 ± 0.055 | 0.264 ± 0.027 | 0.494 ± 0.066 |
| biomedclip | full | 266 | 0.846 ± 0.008 | 0.251 ± 0.007 | 0.525 ± 0.018 |
| biomedclip | age60 | 85 | 0.606 ± 0.052 | 0.244 ± 0.053 | 0.158 ± 0.078 |
| dinov2 | full | 266 | 0.877 ± 0.005 | 0.365 ± 0.030 | 0.668 ± 0.020 |
| dinov2 | age60 | 85 | 0.617 ± 0.019 | 0.266 ± 0.066 | 0.500 ± 0.059 |
| pixels_56 | full | 266 | -4.075 ± 7.859 | -2.826 ± 4.538 | -4.353 ± 6.639 |
| pixels_56 | age60 | 85 | 0.165 ± 0.026 | 0.011 ± 0.062 | -0.042 ± 0.290 |

## A6: per-class recall and Very Mild precision (age60 cohort; mean over repeats)

| model | balanced acc | recall ND | recall VMD | recall MD | precision VMD | share predicted VMD |
|---|---|---|---|---|---|---|
| baseline | 0.513 | 0.649 | 0.290 | 0.600 | 0.467 | 0.220 |
| ft densenet121 | 0.431 | 0.725 | 0.417 | 0.152 | 0.467 | 0.315 |
| ft efficientnet_b0 | 0.412 | 0.784 | 0.386 | 0.067 | 0.488 | 0.282 |
| ft resnet18 | 0.441 | 0.720 | 0.414 | 0.190 | 0.463 | 0.317 |
| ft vit_b_16 | 0.450 | 0.673 | 0.383 | 0.295 | 0.458 | 0.294 |
| P resnet18 | 0.493 | 0.609 | 0.431 | 0.438 | 0.448 | 0.340 |
| P vit_b_16 | 0.501 | 0.607 | 0.486 | 0.410 | 0.494 | 0.349 |
| P clip | 0.455 | 0.513 | 0.472 | 0.381 | 0.454 | 0.370 |
| P biomedclip | 0.496 | 0.584 | 0.410 | 0.495 | 0.471 | 0.309 |
| P dinov2 | 0.538 | 0.558 | 0.476 | 0.581 | 0.493 | 0.341 |
| P pixels_56 | 0.329 | 0.428 | 0.331 | 0.229 | 0.376 | 0.312 |
| PB resnet18 | 0.508 | 0.593 | 0.428 | 0.505 | 0.475 | 0.320 |
| PB vit_b_16 | 0.488 | 0.595 | 0.448 | 0.419 | 0.464 | 0.340 |
| PB clip | 0.494 | 0.555 | 0.414 | 0.514 | 0.473 | 0.311 |
| PB biomedclip | 0.525 | 0.574 | 0.421 | 0.581 | 0.503 | 0.296 |
| PB dinov2 | 0.541 | 0.567 | 0.466 | 0.590 | 0.486 | 0.338 |
| PB pixels_56 | 0.490 | 0.562 | 0.345 | 0.562 | 0.442 | 0.276 |
| S resnet18 | 0.493 | 0.631 | 0.524 | 0.324 | 0.483 | 0.384 |
| S vit_b_16 | 0.490 | 0.654 | 0.455 | 0.362 | 0.481 | 0.335 |
| S clip | 0.487 | 0.567 | 0.407 | 0.486 | 0.425 | 0.338 |
| S biomedclip | 0.507 | 0.595 | 0.441 | 0.486 | 0.467 | 0.335 |
| S dinov2 | 0.541 | 0.588 | 0.500 | 0.533 | 0.492 | 0.359 |

## A6: per-class recall and Very Mild precision (full cohort; mean over repeats)

| model | balanced acc | recall ND | recall VMD | recall MD | precision VMD | share predicted VMD |
|---|---|---|---|---|---|---|
| baseline | 0.639 | 0.771 | 0.507 | 0.638 | 0.375 | 0.227 |
| ft densenet121 | 0.519 | 0.898 | 0.403 | 0.257 | 0.441 | 0.154 |
| ft efficientnet_b0 | 0.549 | 0.910 | 0.500 | 0.238 | 0.525 | 0.162 |
| ft resnet18 | 0.518 | 0.870 | 0.438 | 0.248 | 0.415 | 0.177 |
| ft vit_b_16 | 0.586 | 0.856 | 0.531 | 0.371 | 0.456 | 0.199 |
| P resnet18 | 0.597 | 0.788 | 0.545 | 0.457 | 0.395 | 0.232 |
| P vit_b_16 | 0.610 | 0.805 | 0.510 | 0.514 | 0.410 | 0.209 |
| P clip | 0.595 | 0.769 | 0.559 | 0.457 | 0.386 | 0.243 |
| P biomedclip | 0.678 | 0.783 | 0.614 | 0.638 | 0.446 | 0.231 |
| P dinov2 | 0.660 | 0.811 | 0.597 | 0.571 | 0.436 | 0.230 |
| P pixels_56 | 0.476 | 0.742 | 0.400 | 0.286 | 0.315 | 0.213 |
| PB resnet18 | 0.616 | 0.790 | 0.552 | 0.505 | 0.410 | 0.227 |
| PB vit_b_16 | 0.619 | 0.789 | 0.545 | 0.524 | 0.403 | 0.228 |
| PB clip | 0.634 | 0.778 | 0.497 | 0.629 | 0.397 | 0.210 |
| PB biomedclip | 0.666 | 0.794 | 0.566 | 0.638 | 0.435 | 0.219 |
| PB dinov2 | 0.686 | 0.783 | 0.607 | 0.667 | 0.419 | 0.243 |
| PB pixels_56 | 0.626 | 0.778 | 0.528 | 0.571 | 0.381 | 0.233 |
| S resnet18 | 0.651 | 0.805 | 0.683 | 0.467 | 0.450 | 0.255 |
| S vit_b_16 | 0.620 | 0.814 | 0.645 | 0.400 | 0.422 | 0.256 |
| S clip | 0.593 | 0.776 | 0.621 | 0.381 | 0.376 | 0.277 |
| S biomedclip | 0.639 | 0.792 | 0.676 | 0.448 | 0.421 | 0.270 |
| S dinov2 | 0.662 | 0.795 | 0.676 | 0.514 | 0.436 | 0.260 |

## A6: LLaVA-Med letter mass per slice (mean over option orders)

Design criterion (§4.2): format not followed if the letters get < 0.5 of the first-token probability on most slices.

| question | slices | 25% | median | 75% | max | share < 0.5 |
|---|---|---|---|---|---|---|
| dementia (§4.2) | 86437 | 0.292 | 0.297 | 0.302 | 0.333 | 1.000 |
| age control (A1) | 73444 | 0.278 | 0.285 | 0.292 | 0.333 | 1.000 |
