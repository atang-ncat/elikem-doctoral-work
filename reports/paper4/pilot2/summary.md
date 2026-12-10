# Paper 4 pilot, part 2 (pilot numbers; used only to set parameters)

Models: G, L (Paper 1, r0 f0, age >= 60), G1 and G2 (grouped retrains, new seeds),
P (planted artefact; Pm = same model, mark added to the image), A (age regressor).
Audit images: 396 images of 33 subjects.

## Pilot trainings

Planted artefact (rows/cols 6-15, +2.5, p 0.90 / 0.05):

| model | condition | epochs | clean bal. acc (3-class) | ND called case, clean | ND called case, marked |
|---|---|---|---|---|---|
| densenet121 | P | 6 | 0.333 | 0.000 | 1.000 |
| efficientnet_b0 | P | 7 | 0.333 | 0.066 | 0.989 |
| resnet18 | P | 6 | 0.333 | 0.024 | 1.000 |
| vit_b_16 | P | 6 | 0.314 | 0.068 | 1.000 |


Age regressor (full cohort, non-demented only):

| model | MAE years (ND test) | r | n | epochs |
|---|---|---|---|---|
| densenet121 | 6.605 | 0.942 | 54 | 16 |
| efficientnet_b0 | 6.708 | 0.928 | 54 | 14 |
| resnet18 | 6.834 | 0.937 | 54 | 11 |
| vit_b_16 | 6.660 | 0.934 | 54 | 11 |


Grouped retrains (same recipe and split, new seed; inner validation redrawn):

| model | seed | 3-class bal. acc | binary AUC |
|---|---|---|---|
| densenet121 | original | 0.428 | 0.688 |
| densenet121 | s20261210 | 0.344 | 0.776 |
| densenet121 | s20261211 | 0.355 | 0.746 |
| efficientnet_b0 | original | 0.365 | 0.691 |
| efficientnet_b0 | s20261210 | 0.415 | 0.768 |
| efficientnet_b0 | s20261211 | 0.365 | 0.820 |
| resnet18 | original | 0.615 | 0.739 |
| resnet18 | s20261210 | 0.324 | 0.684 |
| resnet18 | s20261211 | 0.645 | 0.754 |
| vit_b_16 | original | 0.385 | 0.787 |
| vit_b_16 | s20261210 | 0.382 | 0.643 |
| vit_b_16 | s20261211 | 0.555 | 0.688 |


## Detection score, one model per condition (leave-subjects-out only)

AUROC of a classifier on 28 x 28 maps telling two models apart. G-G1, G-G2 and G1-G2
are same-recipe retrains.

| model | method | G-A | G-G1 | G-G2 | G-L | G-P | G-Pm | G1-G2 | L-G1 | L-G2 |
|---|---|---|---|---|---|---|---|---|---|---|
| densenet121 | gradcam | 0.99 | 0.94 | 0.95 | 0.86 | 1.00 | 1.00 | 0.94 | 0.95 | 0.98 |
| densenet121 | ig | 0.99 | 0.98 | 0.95 | 0.96 | 1.00 | 1.00 | 0.91 | 0.98 | 0.94 |
| densenet121 | lrp | 0.74 | 0.72 | 0.83 | 0.78 | 0.71 | 0.76 | 0.81 | 0.76 | 0.83 |
| densenet121 | smoothgrad | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| efficientnet_b0 | gradcam | 1.00 | 0.86 | 0.91 | 0.86 | 0.98 | 0.97 | 0.91 | 0.90 | 0.95 |
| efficientnet_b0 | ig | 0.94 | 0.90 | 0.87 | 0.90 | 0.99 | 1.00 | 0.87 | 0.86 | 0.82 |
| efficientnet_b0 | lrp | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| efficientnet_b0 | smoothgrad | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| resnet18 | gradcam | 1.00 | 0.94 | 0.86 | 0.92 | 0.99 | 1.00 | 0.94 | 0.97 | 0.95 |
| resnet18 | ig | 0.98 | 0.94 | 0.97 | 0.89 | 0.95 | 1.00 | 0.98 | 0.96 | 0.94 |
| resnet18 | lrp | 1.00 | 0.99 | 1.00 | 0.99 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 |
| resnet18 | smoothgrad | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| vit_b_16 | gradcam | 0.97 | 0.94 | 0.89 | 0.89 | 0.95 | 0.97 | 0.92 | 0.90 | 0.86 |
| vit_b_16 | ig | 0.97 | 0.92 | 0.90 | 0.89 | 0.99 | 1.00 | 0.88 | 0.93 | 0.93 |
| vit_b_16 | rollout | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| vit_b_16 | smoothgrad | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 1.00 | 0.99 |


Median AUROC over methods and architectures: retrain pairs 0.96, G-L 0.94, G-Pm 1.00.

## Stability (median over subjects of Spearman, maps at 56 x 56)

| model | method | G-A | G-G1 | G-G2 | G-L | G-P | G-Pm | G1-G2 | L-G1 | L-G2 |
|---|---|---|---|---|---|---|---|---|---|---|
| densenet121 | gradcam | 0.48 | 0.40 | 0.39 | 0.53 | 0.14 | 0.29 | 0.38 | 0.49 | 0.39 |
| densenet121 | ig | 0.94 | 0.95 | 0.95 | 0.95 | 0.93 | 0.93 | 0.96 | 0.95 | 0.95 |
| densenet121 | lrp | 0.44 | 0.36 | 0.33 | 0.46 | 0.32 | 0.33 | 0.29 | 0.39 | 0.34 |
| densenet121 | smoothgrad | 0.42 | 0.48 | 0.58 | 0.47 | 0.36 | 0.49 | 0.56 | 0.42 | 0.55 |
| efficientnet_b0 | gradcam | 0.69 | 0.80 | 0.79 | 0.79 | 0.61 | 0.76 | 0.80 | 0.79 | 0.78 |
| efficientnet_b0 | ig | 0.95 | 0.96 | 0.96 | 0.96 | 0.96 | 0.95 | 0.96 | 0.96 | 0.96 |
| efficientnet_b0 | lrp | 0.71 | 0.46 | 0.86 | 0.58 | 0.43 | 0.43 | 0.51 | 0.86 | 0.53 |
| efficientnet_b0 | smoothgrad | 0.20 | 0.25 | 0.24 | 0.28 | 0.23 | 0.22 | 0.29 | 0.27 | 0.21 |
| resnet18 | gradcam | 0.43 | 0.35 | 0.23 | 0.46 | 0.17 | 0.19 | 0.23 | 0.37 | 0.34 |
| resnet18 | ig | 0.95 | 0.95 | 0.95 | 0.96 | 0.95 | 0.94 | 0.94 | 0.95 | 0.95 |
| resnet18 | lrp | 0.86 | 0.85 | 0.84 | 0.87 | 0.81 | 0.74 | 0.83 | 0.85 | 0.85 |
| resnet18 | smoothgrad | -0.09 | 0.44 | -0.03 | 0.14 | 0.36 | 0.37 | 0.34 | 0.51 | 0.47 |
| vit_b_16 | gradcam | 0.20 | 0.13 | 0.14 | 0.16 | 0.19 | -0.11 | 0.07 | 0.18 | -0.09 |
| vit_b_16 | ig | 0.94 | 0.95 | 0.95 | 0.95 | 0.94 | 0.93 | 0.96 | 0.95 | 0.95 |
| vit_b_16 | rollout | 0.85 | 0.86 | 0.88 | 0.87 | 0.83 | 0.81 | 0.90 | 0.88 | 0.88 |
| vit_b_16 | smoothgrad | 0.81 | 0.90 | 0.90 | 0.90 | 0.62 | 0.55 | 0.91 | 0.90 | 0.90 |


## Planted mark: share of the map on the mark square

The square is 0.0020 of the image; enrichment = share / area.

| model | method | P | Pm | Pm enrichment |
|---|---|---|---|---|
| densenet121 | gradcam | 0.010 | 0.009 | 4.533 |
| densenet121 | ig | 0.000 | 0.017 | 8.344 |
| densenet121 | lrp | 0.001 | 0.004 | 2.030 |
| densenet121 | smoothgrad | 0.003 | 0.003 | 1.339 |
| efficientnet_b0 | gradcam | 0.006 | 0.001 | 0.366 |
| efficientnet_b0 | ig | 0.000 | 0.021 | 10.787 |
| efficientnet_b0 | lrp | 0.001 | 0.004 | 2.192 |
| efficientnet_b0 | smoothgrad | 0.002 | 0.001 | 0.719 |
| resnet18 | gradcam | 0.004 | 0.007 | 3.369 |
| resnet18 | ig | 0.000 | 0.017 | 8.582 |
| resnet18 | lrp | 0.004 | 0.266 | 133.593 |
| resnet18 | smoothgrad | 0.002 | 0.002 | 1.236 |
| vit_b_16 | gradcam | 0.001 | 0.003 | 1.458 |
| vit_b_16 | ig | 0.000 | 0.070 | 35.020 |
| vit_b_16 | rollout | 0.001 | 0.045 | 22.607 |
| vit_b_16 | smoothgrad | 0.002 | 0.036 | 17.887 |


## Location and enrichment: subject means, and retraining spread

retrain spread = largest |mean difference| among G-G1, G-G2, G1-G2;
spread 90% hi = the largest bootstrap 95th percentile of those |differences|.

| measure | model | method | G | G1 | G2 | L | A | L-G | A-G | retrain spread | spread 90% hi |
|---|---|---|---|---|---|---|---|---|---|---|---|
| background_share | densenet121 | gradcam | 0.333 | 0.409 | 0.412 | 0.325 | 0.204 | -0.007 | -0.129 | 0.079 | 0.087 |
| background_share | densenet121 | ig | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| background_share | densenet121 | lrp | 0.199 | 0.232 | 0.279 | 0.188 | 0.191 | -0.011 | -0.008 | 0.080 | 0.100 |
| background_share | densenet121 | smoothgrad | 0.358 | 0.452 | 0.450 | 0.388 | 0.440 | 0.030 | 0.082 | 0.094 | 0.098 |
| background_share | efficientnet_b0 | gradcam | 0.054 | 0.061 | 0.065 | 0.098 | 0.319 | 0.044 | 0.265 | 0.012 | 0.025 |
| background_share | efficientnet_b0 | ig | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| background_share | efficientnet_b0 | lrp | 0.406 | 0.253 | 0.414 | 0.279 | 0.340 | -0.127 | -0.067 | 0.161 | 0.163 |
| background_share | efficientnet_b0 | smoothgrad | 0.489 | 0.410 | 0.401 | 0.479 | 0.488 | -0.010 | -0.001 | 0.089 | 0.094 |
| background_share | resnet18 | gradcam | 0.322 | 0.359 | 0.404 | 0.274 | 0.201 | -0.048 | -0.121 | 0.082 | 0.099 |
| background_share | resnet18 | ig | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| background_share | resnet18 | lrp | 0.116 | 0.138 | 0.114 | 0.087 | 0.084 | -0.029 | -0.032 | 0.025 | 0.027 |
| background_share | resnet18 | smoothgrad | 0.504 | 0.464 | 0.453 | 0.409 | 0.428 | -0.095 | -0.076 | 0.051 | 0.054 |
| background_share | vit_b_16 | gradcam | 0.427 | 0.456 | 0.312 | 0.463 | 0.201 | 0.035 | -0.227 | 0.144 | 0.174 |
| background_share | vit_b_16 | ig | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| background_share | vit_b_16 | rollout | 0.174 | 0.175 | 0.178 | 0.191 | 0.167 | 0.017 | -0.008 | 0.004 | 0.011 |
| background_share | vit_b_16 | smoothgrad | 0.270 | 0.261 | 0.264 | 0.276 | 0.306 | 0.007 | 0.036 | 0.008 | 0.013 |
| brain_share | densenet121 | gradcam | 0.658 | 0.641 | 0.627 | 0.673 | 0.688 | 0.015 | 0.030 | 0.031 | 0.038 |
| brain_share | densenet121 | ig | 0.478 | 0.497 | 0.514 | 0.503 | 0.521 | 0.025 | 0.043 | 0.036 | 0.042 |
| brain_share | densenet121 | lrp | 0.524 | 0.508 | 0.507 | 0.535 | 0.531 | 0.011 | 0.006 | 0.017 | 0.041 |
| brain_share | densenet121 | smoothgrad | 0.636 | 0.590 | 0.612 | 0.585 | 0.592 | -0.051 | -0.043 | 0.046 | 0.051 |
| brain_share | efficientnet_b0 | gradcam | 0.810 | 0.816 | 0.804 | 0.785 | 0.685 | -0.026 | -0.125 | 0.011 | 0.027 |
| brain_share | efficientnet_b0 | ig | 0.533 | 0.548 | 0.533 | 0.531 | 0.537 | -0.002 | 0.003 | 0.015 | 0.021 |
| brain_share | efficientnet_b0 | lrp | 0.470 | 0.461 | 0.460 | 0.495 | 0.494 | 0.024 | 0.023 | 0.011 | 0.012 |
| brain_share | efficientnet_b0 | smoothgrad | 0.581 | 0.609 | 0.533 | 0.592 | 0.659 | 0.011 | 0.079 | 0.076 | 0.084 |
| brain_share | resnet18 | gradcam | 0.669 | 0.641 | 0.626 | 0.691 | 0.676 | 0.022 | 0.007 | 0.043 | 0.053 |
| brain_share | resnet18 | ig | 0.538 | 0.529 | 0.516 | 0.526 | 0.539 | -0.012 | 0.001 | 0.021 | 0.026 |
| brain_share | resnet18 | lrp | 0.247 | 0.224 | 0.208 | 0.282 | 0.352 | 0.035 | 0.105 | 0.038 | 0.051 |
| brain_share | resnet18 | smoothgrad | 0.597 | 0.628 | 0.583 | 0.595 | 0.585 | -0.003 | -0.012 | 0.045 | 0.048 |
| brain_share | vit_b_16 | gradcam | 0.595 | 0.552 | 0.629 | 0.560 | 0.643 | -0.035 | 0.048 | 0.078 | 0.107 |
| brain_share | vit_b_16 | ig | 0.522 | 0.523 | 0.538 | 0.509 | 0.564 | -0.013 | 0.042 | 0.016 | 0.029 |
| brain_share | vit_b_16 | rollout | 0.580 | 0.587 | 0.582 | 0.560 | 0.630 | -0.019 | 0.051 | 0.007 | 0.015 |
| brain_share | vit_b_16 | smoothgrad | 0.524 | 0.555 | 0.558 | 0.538 | 0.610 | 0.014 | 0.086 | 0.034 | 0.039 |
| hippocampus_enrich | densenet121 | gradcam | 1.055 | 1.020 | 1.031 | 1.033 | 1.190 | -0.022 | 0.135 | 0.035 | 0.113 |
| hippocampus_enrich | densenet121 | ig | 0.445 | 0.505 | 0.444 | 0.527 | 0.530 | 0.082 | 0.086 | 0.061 | 0.097 |
| hippocampus_enrich | densenet121 | lrp | 0.779 | 0.839 | 0.825 | 0.792 | 0.777 | 0.013 | -0.002 | 0.061 | 0.434 |
| hippocampus_enrich | densenet121 | smoothgrad | 1.065 | 1.020 | 0.991 | 0.934 | 0.973 | -0.131 | -0.092 | 0.075 | 0.093 |
| hippocampus_enrich | efficientnet_b0 | gradcam | 1.336 | 1.386 | 1.305 | 1.230 | 1.092 | -0.106 | -0.245 | 0.081 | 0.154 |
| hippocampus_enrich | efficientnet_b0 | ig | 0.455 | 0.490 | 0.469 | 0.434 | 0.454 | -0.020 | -0.001 | 0.035 | 0.059 |
| hippocampus_enrich | efficientnet_b0 | lrp | 0.793 | 0.960 | 0.823 | 0.853 | 0.858 | 0.060 | 0.065 | 0.167 | 0.210 |
| hippocampus_enrich | efficientnet_b0 | smoothgrad | 1.028 | 1.038 | 0.932 | 1.002 | 0.994 | -0.026 | -0.034 | 0.105 | 0.177 |
| hippocampus_enrich | resnet18 | gradcam | 1.102 | 1.162 | 1.074 | 1.173 | 1.194 | 0.071 | 0.093 | 0.088 | 0.148 |
| hippocampus_enrich | resnet18 | ig | 0.515 | 0.533 | 0.505 | 0.526 | 0.543 | 0.011 | 0.028 | 0.028 | 0.055 |
| hippocampus_enrich | resnet18 | lrp | 0.798 | 0.876 | 0.655 | 0.918 | 1.006 | 0.120 | 0.208 | 0.220 | 0.326 |
| hippocampus_enrich | resnet18 | smoothgrad | 0.932 | 1.025 | 1.034 | 0.967 | 1.002 | 0.034 | 0.070 | 0.102 | 0.127 |
| hippocampus_enrich | vit_b_16 | gradcam | 1.004 | 0.894 | 0.990 | 0.928 | 0.963 | -0.075 | -0.041 | 0.109 | 0.214 |
| hippocampus_enrich | vit_b_16 | ig | 0.493 | 0.494 | 0.561 | 0.491 | 0.492 | -0.001 | -0.001 | 0.068 | 0.095 |
| hippocampus_enrich | vit_b_16 | rollout | 0.824 | 0.847 | 0.968 | 0.842 | 1.016 | 0.018 | 0.192 | 0.144 | 0.202 |
| hippocampus_enrich | vit_b_16 | smoothgrad | 1.009 | 0.936 | 1.081 | 0.955 | 1.039 | -0.053 | 0.031 | 0.145 | 0.180 |
| lateral_ventricles_enrich | densenet121 | gradcam | 1.098 | 1.014 | 1.031 | 1.120 | 1.235 | 0.023 | 0.138 | 0.084 | 0.185 |
| lateral_ventricles_enrich | densenet121 | ig | 1.586 | 2.317 | 1.877 | 2.105 | 2.288 | 0.519 | 0.702 | 0.731 | 0.807 |
| lateral_ventricles_enrich | densenet121 | lrp | 1.234 | 0.783 | 0.875 | 0.864 | 1.264 | -0.370 | 0.030 | 0.451 | 0.847 |
| lateral_ventricles_enrich | densenet121 | smoothgrad | 1.180 | 1.064 | 1.009 | 1.048 | 1.061 | -0.131 | -0.118 | 0.171 | 0.199 |
| lateral_ventricles_enrich | efficientnet_b0 | gradcam | 1.407 | 1.414 | 1.417 | 1.384 | 1.207 | -0.024 | -0.201 | 0.009 | 0.104 |
| lateral_ventricles_enrich | efficientnet_b0 | ig | 2.419 | 2.277 | 2.481 | 2.246 | 2.151 | -0.173 | -0.268 | 0.204 | 0.275 |
| lateral_ventricles_enrich | efficientnet_b0 | lrp | 1.424 | 1.101 | 1.206 | 1.496 | 1.626 | 0.072 | 0.202 | 0.323 | 0.372 |
| lateral_ventricles_enrich | efficientnet_b0 | smoothgrad | 1.156 | 1.258 | 1.417 | 1.063 | 0.743 | -0.092 | -0.412 | 0.262 | 0.348 |
| lateral_ventricles_enrich | resnet18 | gradcam | 1.130 | 1.151 | 0.969 | 1.200 | 1.204 | 0.070 | 0.074 | 0.182 | 0.253 |
| lateral_ventricles_enrich | resnet18 | ig | 2.026 | 1.943 | 1.699 | 2.002 | 1.984 | -0.024 | -0.042 | 0.326 | 0.395 |
| lateral_ventricles_enrich | resnet18 | lrp | 1.689 | 2.278 | 1.323 | 2.398 | 2.877 | 0.710 | 1.189 | 0.955 | 1.180 |
| lateral_ventricles_enrich | resnet18 | smoothgrad | 0.943 | 1.090 | 1.064 | 1.029 | 0.988 | 0.087 | 0.046 | 0.147 | 0.168 |
| lateral_ventricles_enrich | vit_b_16 | gradcam | 0.906 | 0.870 | 1.014 | 0.893 | 0.887 | -0.013 | -0.019 | 0.144 | 0.253 |
| lateral_ventricles_enrich | vit_b_16 | ig | 2.053 | 2.047 | 2.038 | 1.842 | 1.916 | -0.211 | -0.138 | 0.015 | 0.148 |
| lateral_ventricles_enrich | vit_b_16 | rollout | 0.977 | 1.119 | 1.190 | 1.031 | 1.371 | 0.054 | 0.394 | 0.213 | 0.331 |
| lateral_ventricles_enrich | vit_b_16 | smoothgrad | 1.473 | 1.342 | 1.540 | 1.271 | 1.435 | -0.202 | -0.038 | 0.198 | 0.301 |
| rim_share | densenet121 | gradcam | 0.277 | 0.304 | 0.300 | 0.274 | 0.232 | -0.003 | -0.045 | 0.028 | 0.034 |
| rim_share | densenet121 | ig | 0.441 | 0.420 | 0.401 | 0.417 | 0.398 | -0.024 | -0.044 | 0.040 | 0.047 |
| rim_share | densenet121 | lrp | 0.401 | 0.408 | 0.413 | 0.389 | 0.392 | -0.012 | -0.010 | 0.011 | 0.033 |
| rim_share | densenet121 | smoothgrad | 0.276 | 0.329 | 0.305 | 0.328 | 0.332 | 0.052 | 0.056 | 0.053 | 0.058 |
| rim_share | efficientnet_b0 | gradcam | 0.120 | 0.133 | 0.137 | 0.166 | 0.244 | 0.045 | 0.124 | 0.016 | 0.030 |
| rim_share | efficientnet_b0 | ig | 0.380 | 0.371 | 0.380 | 0.384 | 0.380 | 0.004 | -0.001 | 0.010 | 0.014 |
| rim_share | efficientnet_b0 | lrp | 0.444 | 0.455 | 0.453 | 0.425 | 0.426 | -0.019 | -0.018 | 0.011 | 0.013 |
| rim_share | efficientnet_b0 | smoothgrad | 0.326 | 0.313 | 0.359 | 0.319 | 0.263 | -0.007 | -0.063 | 0.047 | 0.054 |
| rim_share | resnet18 | gradcam | 0.263 | 0.270 | 0.302 | 0.239 | 0.232 | -0.023 | -0.030 | 0.039 | 0.048 |
| rim_share | resnet18 | ig | 0.386 | 0.387 | 0.397 | 0.398 | 0.372 | 0.011 | -0.014 | 0.010 | 0.016 |
| rim_share | resnet18 | lrp | 0.703 | 0.703 | 0.732 | 0.667 | 0.559 | -0.036 | -0.144 | 0.029 | 0.047 |
| rim_share | resnet18 | smoothgrad | 0.338 | 0.304 | 0.332 | 0.321 | 0.323 | -0.017 | -0.015 | 0.034 | 0.037 |
| rim_share | vit_b_16 | gradcam | 0.329 | 0.377 | 0.289 | 0.356 | 0.285 | 0.028 | -0.044 | 0.088 | 0.116 |
| rim_share | vit_b_16 | ig | 0.390 | 0.397 | 0.381 | 0.412 | 0.333 | 0.021 | -0.058 | 0.016 | 0.026 |
| rim_share | vit_b_16 | rollout | 0.332 | 0.346 | 0.346 | 0.363 | 0.282 | 0.031 | -0.051 | 0.013 | 0.024 |
| rim_share | vit_b_16 | smoothgrad | 0.403 | 0.381 | 0.378 | 0.398 | 0.315 | -0.005 | -0.087 | 0.025 | 0.031 |


Median over architectures and methods:

| measure | retrain spread | spread 90% hi | share of L-G within spread |
|---|---|---|---|
| background_share | 0.038 | 0.041 | 0.750 |
| brain_share | 0.033 | 0.040 | 0.750 |
| hippocampus_enrich | 0.085 | 0.151 | 0.812 |
| lateral_ventricles_enrich | 0.201 | 0.288 | 0.812 |
| rim_share | 0.026 | 0.033 | 0.562 |


## Background ablation (scalp, skull, eyes and mark set to background)

| ('model', '') | ('drop', 'G') | ('drop', 'G1') | ('drop', 'G2') | ('drop', 'L') | ('drop', 'P') | ('drop', 'Pm') | ('flip', 'G') | ('flip', 'G1') | ('flip', 'G2') | ('flip', 'L') | ('flip', 'P') | ('flip', 'Pm') |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| densenet121 | 0.36 | 0.22 | 0.07 | 0.41 | 0.04 | 0.58 | 0.43 | 0.30 | 0.22 | 0.42 | 0.00 | 1.00 |
| efficientnet_b0 | 0.37 | 0.32 | 0.24 | 0.64 | 0.13 | 0.57 | 0.43 | 0.59 | 0.31 | 0.68 | 0.12 | 0.97 |
| resnet18 | 0.21 | 0.20 | 0.36 | 0.61 | 0.03 | 0.60 | 0.34 | 0.33 | 0.52 | 0.62 | 0.03 | 0.99 |
| vit_b_16 | 0.24 | 0.30 | 0.27 | 0.40 | 0.07 | 0.54 | 0.29 | 0.39 | 0.42 | 0.42 | 0.07 | 0.98 |


## H2a in the pilot: age regressor A vs GF, enrichment on the audit images

One-sided 90% bound of A - GF over subjects (2000 resamples); non-inferior if above
minus the margin. LRP rows for EfficientNet-B0 dropped (not used).

| measure | model | method | G | GF | A | A-GF | 90% CI low | margin | non-inferior |
|---|---|---|---|---|---|---|---|---|---|
| hippocampus_enrich | densenet121 | gradcam | 1.06 | 0.98 | 1.19 | 0.21 | 0.15 | 0.15 | True |
| hippocampus_enrich | densenet121 | ig | 0.44 | 0.37 | 0.53 | 0.16 | 0.14 | 0.15 | True |
| hippocampus_enrich | densenet121 | lrp | 0.78 | 0.80 | 0.78 | -0.02 | -0.28 | 0.15 | False |
| hippocampus_enrich | densenet121 | smoothgrad | 1.07 | 1.01 | 0.97 | -0.03 | -0.05 | 0.15 | True |
| hippocampus_enrich | efficientnet_b0 | gradcam | 1.34 | 1.31 | 1.09 | -0.22 | -0.34 | 0.15 | False |
| hippocampus_enrich | efficientnet_b0 | ig | 0.45 | 0.38 | 0.45 | 0.08 | 0.05 | 0.15 | True |
| hippocampus_enrich | efficientnet_b0 | smoothgrad | 1.03 | 1.04 | 0.99 | -0.05 | -0.09 | 0.15 | True |
| hippocampus_enrich | resnet18 | gradcam | 1.10 | 1.15 | 1.19 | 0.05 | -0.03 | 0.15 | True |
| hippocampus_enrich | resnet18 | ig | 0.52 | 0.45 | 0.54 | 0.09 | 0.06 | 0.15 | True |
| hippocampus_enrich | resnet18 | lrp | 0.80 | 1.06 | 1.01 | -0.05 | -0.17 | 0.15 | False |
| hippocampus_enrich | resnet18 | smoothgrad | 0.93 | 1.00 | 1.00 | 0.00 | -0.03 | 0.15 | True |
| hippocampus_enrich | vit_b_16 | gradcam | 1.00 | 0.98 | 0.96 | -0.01 | -0.11 | 0.15 | True |
| hippocampus_enrich | vit_b_16 | ig | 0.49 | 0.56 | 0.49 | -0.07 | -0.11 | 0.15 | True |
| hippocampus_enrich | vit_b_16 | rollout | 0.82 | 0.83 | 1.02 | 0.18 | 0.11 | 0.15 | True |
| hippocampus_enrich | vit_b_16 | smoothgrad | 1.01 | 1.12 | 1.04 | -0.08 | -0.13 | 0.15 | True |
| lateral_ventricles_enrich | densenet121 | gradcam | 1.10 | 1.07 | 1.24 | 0.16 | 0.08 | 0.30 | True |
| lateral_ventricles_enrich | densenet121 | ig | 1.59 | 1.65 | 2.29 | 0.64 | 0.56 | 0.30 | True |
| lateral_ventricles_enrich | densenet121 | lrp | 1.23 | 0.92 | 1.26 | 0.34 | 0.06 | 0.30 | True |
| lateral_ventricles_enrich | densenet121 | smoothgrad | 1.18 | 0.99 | 1.06 | 0.08 | 0.05 | 0.30 | True |
| lateral_ventricles_enrich | efficientnet_b0 | gradcam | 1.41 | 1.13 | 1.21 | 0.08 | -0.01 | 0.30 | True |
| lateral_ventricles_enrich | efficientnet_b0 | ig | 2.42 | 2.07 | 2.15 | 0.08 | -0.06 | 0.30 | True |
| lateral_ventricles_enrich | efficientnet_b0 | smoothgrad | 1.16 | 0.93 | 0.74 | -0.19 | -0.22 | 0.30 | True |
| lateral_ventricles_enrich | resnet18 | gradcam | 1.13 | 1.19 | 1.20 | 0.02 | -0.06 | 0.30 | True |
| lateral_ventricles_enrich | resnet18 | ig | 2.03 | 1.68 | 1.98 | 0.31 | 0.22 | 0.30 | True |
| lateral_ventricles_enrich | resnet18 | lrp | 1.69 | 1.59 | 2.88 | 1.29 | 1.00 | 0.30 | True |
| lateral_ventricles_enrich | resnet18 | smoothgrad | 0.94 | 1.06 | 0.99 | -0.07 | -0.09 | 0.30 | True |
| lateral_ventricles_enrich | vit_b_16 | gradcam | 0.91 | 0.89 | 0.89 | -0.01 | -0.08 | 0.30 | True |
| lateral_ventricles_enrich | vit_b_16 | ig | 2.05 | 2.01 | 1.92 | -0.10 | -0.20 | 0.30 | True |
| lateral_ventricles_enrich | vit_b_16 | rollout | 0.98 | 0.96 | 1.37 | 0.41 | 0.32 | 0.30 | True |
| lateral_ventricles_enrich | vit_b_16 | smoothgrad | 1.47 | 1.50 | 1.44 | -0.07 | -0.15 | 0.30 | True |


Non-inferior cells: hippocampus_enrich 12 of 15, lateral_ventricles_enrich 15 of 15

