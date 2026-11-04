# Paper 1 secondary analyses

Differences: repeat-mean metric, 95% paired subject-level bootstrap CI (2000 resamples); * = CI excludes zero. Grouped protocol unless stated.

## C1: leaked minus grouped

### age60

| model | image accuracy | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|---|
| densenet121 | +0.461 | +0.338 [+0.278, +0.399] * | +0.569 [+0.525, +0.612] * | +0.583 [+0.504, +0.659] * |
| efficientnet_b0 | +0.437 | +0.354 [+0.297, +0.413] * | +0.588 [+0.550, +0.625] * | +0.614 [+0.542, +0.685] * |
| resnet18 | +0.463 | +0.347 [+0.292, +0.403] * | +0.559 [+0.507, +0.607] * | +0.586 [+0.512, +0.661] * |
| vit_b_16 | +0.482 | +0.351 [+0.293, +0.414] * | +0.550 [+0.501, +0.598] * | +0.617 [+0.537, +0.697] * |

### full

| model | image accuracy | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|---|
| densenet121 | +0.224 | +0.144 [+0.114, +0.178] * | +0.481 [+0.427, +0.530] * | +0.597 [+0.527, +0.671] * |
| efficientnet_b0 | +0.210 | +0.130 [+0.099, +0.162] * | +0.451 [+0.405, +0.491] * | +0.500 [+0.421, +0.585] * |
| resnet18 | +0.241 | +0.152 [+0.120, +0.185] * | +0.482 [+0.439, +0.521] * | +0.562 [+0.493, +0.634] * |
| vit_b_16 | +0.242 | +0.121 [+0.091, +0.153] * | +0.414 [+0.359, +0.467] * | +0.469 [+0.387, +0.552] * |

## Architectures, pairwise (first minus second)

### age60

| pair | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| densenet121 − efficientnet_b0 | +0.016 [-0.023, +0.055] | +0.019 [-0.021, +0.061] | +0.031 [-0.041, +0.098] |
| densenet121 − resnet18 | +0.009 [-0.030, +0.048] | -0.010 [-0.049, +0.029] | +0.003 [-0.071, +0.081] |
| densenet121 − vit_b_16 | +0.013 [-0.032, +0.057] | -0.019 [-0.060, +0.023] | +0.034 [-0.040, +0.106] |
| efficientnet_b0 − resnet18 | -0.007 [-0.053, +0.037] | -0.029 [-0.076, +0.014] | -0.028 [-0.100, +0.047] |
| efficientnet_b0 − vit_b_16 | -0.003 [-0.050, +0.044] | -0.038 [-0.082, +0.005] | +0.003 [-0.056, +0.063] |
| resnet18 − vit_b_16 | +0.004 [-0.041, +0.053] | -0.009 [-0.055, +0.036] | +0.031 [-0.051, +0.111] |

### full

| pair | binary_auc | 3class_balanced_acc | 3class_recall_VMD |
|---|---|---|---|
| densenet121 − efficientnet_b0 | -0.015 [-0.035, +0.004] | -0.030 [-0.069, +0.009] | -0.097 [-0.154, -0.040] * |
| densenet121 − resnet18 | +0.008 [-0.012, +0.029] | +0.001 [-0.047, +0.051] | -0.034 [-0.098, +0.024] |
| densenet121 − vit_b_16 | -0.024 [-0.043, -0.005] * | -0.067 [-0.111, -0.023] * | -0.128 [-0.203, -0.053] * |
| efficientnet_b0 − resnet18 | +0.023 [-0.000, +0.045] | +0.031 [-0.008, +0.069] | +0.062 [-0.007, +0.129] |
| efficientnet_b0 − vit_b_16 | -0.009 [-0.029, +0.012] | -0.037 [-0.081, +0.008] | -0.031 [-0.107, +0.043] |
| resnet18 − vit_b_16 | -0.032 [-0.050, -0.014] * | -0.068 [-0.106, -0.031] * | -0.093 [-0.155, -0.029] * |

## Vote, ordinal error, calibration, ND recall by age (grouped)

| cohort | model | bal. acc (mean logits) | bal. acc (vote) | VMD recall (vote) | ordinal MAE | ECE 3-class | ECE P(VMD) | ND recall <60 | ND recall ≥60 |
|---|---|---|---|---|---|---|---|---|---|
| age60 | densenet121 | 0.431 | 0.439 | 0.417 | 0.541 | 0.291 | 0.234 | nan | 0.725 |
| age60 | efficientnet_b0 | 0.412 | 0.408 | 0.369 | 0.535 | 0.225 | 0.152 | nan | 0.784 |
| age60 | resnet18 | 0.441 | 0.427 | 0.410 | 0.534 | 0.241 | 0.205 | nan | 0.720 |
| age60 | vit_b_16 | 0.450 | 0.452 | 0.376 | 0.579 | 0.248 | 0.203 | nan | 0.673 |
| full | densenet121 | 0.519 | 0.520 | 0.407 | 0.262 | 0.100 | 0.086 | 0.991 | 0.699 |
| full | efficientnet_b0 | 0.549 | 0.545 | 0.503 | 0.238 | 0.094 | 0.079 | 0.993 | 0.732 |
| full | resnet18 | 0.518 | 0.529 | 0.445 | 0.283 | 0.149 | 0.126 | 0.983 | 0.628 |
| full | vit_b_16 | 0.586 | 0.589 | 0.538 | 0.268 | 0.100 | 0.080 | 0.990 | 0.569 |

## Confusion matrices (grouped, subjects summed over 5 repeats; rows true, columns predicted ND/VMD/MD)

- age60 / densenet121: ND: [308, 97, 20]; VMD: [155, 121, 14]; MD: [49, 40, 16]
- age60 / efficientnet_b0: ND: [333, 88, 4]; VMD: [171, 112, 7]; MD: [67, 31, 7]
- age60 / resnet18: ND: [306, 106, 13]; VMD: [150, 120, 20]; MD: [51, 34, 20]
- age60 / vit_b_16: ND: [286, 103, 36]; VMD: [143, 111, 36]; MD: [47, 27, 31]
- full / densenet121: ND: [1194, 100, 36]; VMD: [136, 117, 37]; MD: [29, 49, 27]
- full / efficientnet_b0: ND: [1210, 96, 24]; VMD: [126, 145, 19]; MD: [41, 39, 25]
- full / resnet18: ND: [1157, 133, 40]; VMD: [128, 127, 35]; MD: [33, 46, 26]
- full / vit_b_16: ND: [1138, 144, 48]; VMD: [96, 154, 40]; MD: [20, 46, 39]

## Moderate (CDR 2) subjects: predicted class per repeat

- OAS1_0308 (age 78): {'ND': 43, 'VMD': 19, 'MD': 18} over 80 predictions; grouped only: {'VMD': 17, 'ND': 14, 'MD': 9}
- OAS1_0351 (age 86): {'VMD': 42, 'ND': 30, 'MD': 8} over 80 predictions; grouped only: {'VMD': 25, 'MD': 8, 'ND': 7}
