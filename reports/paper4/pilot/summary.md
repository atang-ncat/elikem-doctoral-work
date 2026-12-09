# Paper 4 pilot (src/paper4_pilot_report.py)

PILOT. 8 models of runs/attribution/ (repeat 0, fold 0, age >= 60, grouped and leaked) and the same architectures at random weights. Audit set: 396 images, 33 subjects. Numbers here set parameters only.

## Implementation checks

| model | kind | check | value |
|---|---|---|---|
| ResNet18 | random | lrp conservation median | 0.989 |
| ResNet18 | grouped | lrp conservation median | 0.130 |
| ResNet18 | leaked | lrp conservation median | 0.211 |
| DenseNet121 | random | lrp conservation median | 0.939 |
| DenseNet121 | grouped | lrp conservation median | 0.853 |
| DenseNet121 | leaked | lrp conservation median | 0.881 |
| EfficientNet-B0 | random | lrp conservation median | 0.000 |
| EfficientNet-B0 | grouped | lrp conservation median | 7.199 |
| EfficientNet-B0 | leaked | lrp conservation median | 1.188 |
| ViT-B/16 | random | rollout attention max |logit diff| | 0.000 |
| ViT-B/16 | grouped | rollout attention max |logit diff| | 0.000 |
| ViT-B/16 | leaked | rollout attention max |logit diff| | 0.000 |

LRP conservation = summed input relevance / target logit (1 = conserved). Rollout check: largest logit difference between the model and the re-implemented attention.

## Time per image (ms, trained models, one RTX 6000 Ada)

| model | gradcam | ig | lrp | rollout | smoothgrad | all methods |
|---|---|---|---|---|---|---|
| DenseNet121 | 2.5 | 80.3 | 14.3 |  | 36.3 | 133.4 |
| EfficientNet-B0 | 1.5 | 40.9 | 10.7 |  | 30.1 | 83.2 |
| ResNet18 | 0.8 | 19.9 | 3.6 |  | 13.5 | 37.7 |
| ViT-B/16 | 7.3 | 280.7 |  | 7.5 | 89.5 | 385.1 |

Faithfulness (deletion + insertion, all methods and the random order), ms per image: DenseNet121 118, EfficientNet-B0 70, ResNet18 33, ViT-B/16 422.

Projection for the core study: about 396 audit images per fold (this fold), 5 folds; 13 model-explanations per image and architecture, plus 4 on fold 0; faithfulness on a quarter of the images for 6 trained conditions. The full-cohort set (GF, A) adds images not counted here.

| model | explanations | GPU-h maps | GPU-h faithfulness |
|---|---|---|---|
| DenseNet121 | 27324 | 1.01 | 0.10 |
| EfficientNet-B0 | 27324 | 0.63 | 0.06 |
| ResNet18 | 27324 | 0.29 | 0.03 |
| ViT-B/16 | 27324 | 2.92 | 0.35 |
| total | | 4.85 | 0.53 |

## Sanity check: maps of trained vs random-weight networks

Median per-image Spearman correlation (maps pooled to 56 x 56). High = the map reflects the architecture more than what was learned.

| model | method | grouped vs random | leaked vs random |
|---|---|---|---|
| DenseNet121 | gradcam | 0.20 | 0.30 |
| DenseNet121 | ig | 0.94 | 0.94 |
| DenseNet121 | lrp | 0.57 | 0.62 |
| DenseNet121 | smoothgrad | 0.56 | 0.41 |
| EfficientNet-B0 | gradcam | 0.17 | 0.21 |
| EfficientNet-B0 | ig | 0.95 | 0.95 |
| EfficientNet-B0 | lrp | nan | nan |
| EfficientNet-B0 | smoothgrad | 0.15 | 0.10 |
| ResNet18 | gradcam | 0.20 | 0.33 |
| ResNet18 | ig | 0.95 | 0.95 |
| ResNet18 | lrp | 0.85 | 0.87 |
| ResNet18 | smoothgrad | 0.16 | 0.70 |
| ViT-B/16 | gradcam | 0.17 | -0.09 |
| ViT-B/16 | ig | 0.93 | 0.93 |
| ViT-B/16 | rollout | -0.02 | -0.01 |
| ViT-B/16 | smoothgrad | -0.67 | -0.64 |

## Location (means over images)

Area reference (what a uniform map gives): rim DenseNet121 0.328, EfficientNet-B0 0.328, ResNet18 0.328, ViT-B/16 0.328; brain 0.585 of the head. Enrichment 1 = the region's share of brain area.

| model | method | kind | background_share | rim_share | brain_share | hipp_vent_enrich | occipital_enrich |
|---|---|---|---|---|---|---|---|
| DenseNet121 | gradcam | grouped | 0.333 | 0.277 | 0.658 | 1.027 | 1.183 |
| DenseNet121 | gradcam | leaked | 0.325 | 0.274 | 0.673 | 1.057 | 1.254 |
| DenseNet121 | gradcam | random | 0.412 | 0.354 | 0.554 | 0.887 | 1.532 |
| DenseNet121 | ig | grouped | 0.000 | 0.441 | 0.478 | 1.123 | 0.819 |
| DenseNet121 | ig | leaked | 0.000 | 0.417 | 0.503 | 1.465 | 0.714 |
| DenseNet121 | ig | random | 0.000 | 0.468 | 0.429 | 1.296 | 0.526 |
| DenseNet121 | lrp | grouped | 0.199 | 0.401 | 0.524 | 0.980 | 1.056 |
| DenseNet121 | lrp | leaked | 0.188 | 0.389 | 0.535 | 0.878 | 0.972 |
| DenseNet121 | lrp | random | 0.126 | 0.614 | 0.319 | 1.092 | 0.779 |
| DenseNet121 | smoothgrad | grouped | 0.358 | 0.276 | 0.636 | 1.119 | 1.017 |
| DenseNet121 | smoothgrad | leaked | 0.388 | 0.328 | 0.585 | 0.980 | 1.350 |
| DenseNet121 | smoothgrad | random | 0.448 | 0.313 | 0.602 | 1.006 | 0.978 |
| EfficientNet-B0 | gradcam | grouped | 0.054 | 0.120 | 0.810 | 1.350 | 0.842 |
| EfficientNet-B0 | gradcam | leaked | 0.098 | 0.166 | 0.785 | 1.305 | 1.042 |
| EfficientNet-B0 | gradcam | random | 0.415 | 0.338 | 0.578 | 0.984 | 1.124 |
| EfficientNet-B0 | ig | grouped | 0.000 | 0.380 | 0.533 | 1.659 | 0.614 |
| EfficientNet-B0 | ig | leaked | 0.000 | 0.384 | 0.531 | 1.553 | 0.658 |
| EfficientNet-B0 | ig | random | 0.000 | 0.395 | 0.500 | 1.488 | 0.502 |
| EfficientNet-B0 | lrp | grouped | 0.406 | 0.444 | 0.470 | 1.149 | 0.943 |
| EfficientNet-B0 | lrp | leaked | 0.279 | 0.425 | 0.495 | 1.200 | 1.008 |
| EfficientNet-B0 | lrp | random | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| EfficientNet-B0 | smoothgrad | grouped | 0.489 | 0.326 | 0.581 | 1.101 | 0.982 |
| EfficientNet-B0 | smoothgrad | leaked | 0.479 | 0.319 | 0.592 | 1.044 | 1.026 |
| EfficientNet-B0 | smoothgrad | random | 0.387 | 0.293 | 0.624 | 1.107 | 0.950 |
| ResNet18 | gradcam | grouped | 0.322 | 0.263 | 0.669 | 1.113 | 0.940 |
| ResNet18 | gradcam | leaked | 0.274 | 0.239 | 0.691 | 1.187 | 0.885 |
| ResNet18 | gradcam | random | 0.388 | 0.346 | 0.558 | 1.001 | 1.012 |
| ResNet18 | ig | grouped | 0.000 | 0.386 | 0.538 | 1.417 | 0.575 |
| ResNet18 | ig | leaked | 0.000 | 0.398 | 0.526 | 1.410 | 0.626 |
| ResNet18 | ig | random | 0.000 | 0.440 | 0.459 | 1.335 | 0.542 |
| ResNet18 | lrp | grouped | 0.116 | 0.703 | 0.247 | 1.251 | 1.009 |
| ResNet18 | lrp | leaked | 0.087 | 0.667 | 0.282 | 1.564 | 1.158 |
| ResNet18 | lrp | random | 0.079 | 0.545 | 0.361 | 1.294 | 0.875 |
| ResNet18 | smoothgrad | grouped | 0.504 | 0.338 | 0.597 | 0.918 | 1.256 |
| ResNet18 | smoothgrad | leaked | 0.409 | 0.321 | 0.595 | 1.000 | 1.015 |
| ResNet18 | smoothgrad | random | 0.423 | 0.305 | 0.613 | 0.992 | 1.016 |
| ViT-B/16 | gradcam | grouped | 0.427 | 0.329 | 0.595 | 0.926 | 1.240 |
| ViT-B/16 | gradcam | leaked | 0.463 | 0.356 | 0.560 | 0.895 | 1.177 |
| ViT-B/16 | gradcam | random | 0.295 | 0.326 | 0.573 | 1.185 | 0.903 |
| ViT-B/16 | ig | grouped | 0.000 | 0.390 | 0.522 | 1.393 | 0.603 |
| ViT-B/16 | ig | leaked | 0.000 | 0.412 | 0.509 | 1.270 | 0.599 |
| ViT-B/16 | ig | random | 0.000 | 0.393 | 0.517 | 1.111 | 0.543 |
| ViT-B/16 | rollout | grouped | 0.174 | 0.332 | 0.580 | 0.952 | 1.401 |
| ViT-B/16 | rollout | leaked | 0.191 | 0.363 | 0.560 | 0.986 | 1.276 |
| ViT-B/16 | rollout | random | 0.504 | 0.329 | 0.585 | 0.925 | 1.013 |
| ViT-B/16 | smoothgrad | grouped | 0.270 | 0.403 | 0.524 | 1.244 | 1.274 |
| ViT-B/16 | smoothgrad | leaked | 0.276 | 0.398 | 0.538 | 1.110 | 1.158 |
| ViT-B/16 | smoothgrad | random | 0.577 | 0.299 | 0.629 | 0.873 | 1.002 |

## Leaked minus grouped, readable measures (one model each; no retraining null yet)

Paired bootstrap over subjects. These show the size of differences between one leaked and one grouped model; they cannot separate leakage from retraining noise, which needs G' models.

| model | method | measure | leaked - grouped | ci_lo | ci_hi |
|---|---|---|---|---|---|
| DenseNet121 | gradcam | rim_share | -0.003 | -0.013 | 0.007 |
| DenseNet121 | gradcam | brain_share | 0.015 | 0.004 | 0.025 |
| DenseNet121 | gradcam | background_share | -0.007 | -0.023 | 0.008 |
| DenseNet121 | ig | rim_share | -0.024 | -0.036 | -0.012 |
| DenseNet121 | ig | brain_share | 0.025 | 0.017 | 0.033 |
| DenseNet121 | ig | background_share | 0.000 | 0.000 | 0.000 |
| DenseNet121 | lrp | rim_share | -0.012 | -0.039 | 0.015 |
| DenseNet121 | lrp | brain_share | 0.011 | -0.012 | 0.034 |
| DenseNet121 | lrp | background_share | -0.011 | -0.031 | 0.011 |
| DenseNet121 | smoothgrad | rim_share | 0.052 | 0.047 | 0.056 |
| DenseNet121 | smoothgrad | brain_share | -0.051 | -0.056 | -0.045 |
| DenseNet121 | smoothgrad | background_share | 0.030 | 0.020 | 0.041 |
| EfficientNet-B0 | gradcam | rim_share | 0.045 | 0.030 | 0.064 |
| EfficientNet-B0 | gradcam | brain_share | -0.026 | -0.044 | -0.008 |
| EfficientNet-B0 | gradcam | background_share | 0.044 | 0.030 | 0.061 |
| EfficientNet-B0 | ig | rim_share | 0.004 | -0.003 | 0.010 |
| EfficientNet-B0 | ig | brain_share | -0.002 | -0.009 | 0.005 |
| EfficientNet-B0 | ig | background_share | 0.000 | 0.000 | 0.000 |
| EfficientNet-B0 | lrp | rim_share | -0.019 | -0.022 | -0.016 |
| EfficientNet-B0 | lrp | brain_share | 0.024 | 0.022 | 0.027 |
| EfficientNet-B0 | lrp | background_share | -0.127 | -0.131 | -0.124 |
| EfficientNet-B0 | smoothgrad | rim_share | -0.007 | -0.011 | -0.003 |
| EfficientNet-B0 | smoothgrad | brain_share | 0.011 | 0.007 | 0.015 |
| EfficientNet-B0 | smoothgrad | background_share | -0.010 | -0.018 | -0.003 |
| ResNet18 | gradcam | rim_share | -0.023 | -0.033 | -0.014 |
| ResNet18 | gradcam | brain_share | 0.022 | 0.008 | 0.036 |
| ResNet18 | gradcam | background_share | -0.048 | -0.062 | -0.034 |
| ResNet18 | ig | rim_share | 0.011 | 0.005 | 0.018 |
| ResNet18 | ig | brain_share | -0.012 | -0.018 | -0.005 |
| ResNet18 | ig | background_share | 0.000 | 0.000 | 0.000 |
| ResNet18 | lrp | rim_share | -0.036 | -0.054 | -0.018 |
| ResNet18 | lrp | brain_share | 0.035 | 0.020 | 0.051 |
| ResNet18 | lrp | background_share | -0.029 | -0.032 | -0.026 |
| ResNet18 | smoothgrad | rim_share | -0.017 | -0.022 | -0.013 |
| ResNet18 | smoothgrad | brain_share | -0.003 | -0.008 | 0.003 |
| ResNet18 | smoothgrad | background_share | -0.095 | -0.098 | -0.091 |
| ViT-B/16 | gradcam | rim_share | 0.028 | 0.007 | 0.049 |
| ViT-B/16 | gradcam | brain_share | -0.035 | -0.059 | -0.012 |
| ViT-B/16 | gradcam | background_share | 0.035 | -0.003 | 0.072 |
| ViT-B/16 | ig | rim_share | 0.021 | 0.008 | 0.034 |
| ViT-B/16 | ig | brain_share | -0.013 | -0.026 | 0.000 |
| ViT-B/16 | ig | background_share | 0.000 | 0.000 | 0.000 |
| ViT-B/16 | rollout | rim_share | 0.031 | 0.020 | 0.042 |
| ViT-B/16 | rollout | brain_share | -0.019 | -0.031 | -0.009 |
| ViT-B/16 | rollout | background_share | 0.017 | 0.011 | 0.024 |
| ViT-B/16 | smoothgrad | rim_share | -0.005 | -0.010 | 0.001 |
| ViT-B/16 | smoothgrad | brain_share | 0.014 | 0.008 | 0.020 |
| ViT-B/16 | smoothgrad | background_share | 0.007 | 0.000 | 0.013 |

## Agreement between the grouped and leaked maps of the same image (median)

| model | method | spearman | top10_iou |
|---|---|---|---|
| DenseNet121 | gradcam | 0.590 | 0.198 |
| DenseNet121 | ig | 0.951 | 0.371 |
| DenseNet121 | lrp | 0.464 | 0.079 |
| DenseNet121 | smoothgrad | 0.481 | 0.111 |
| EfficientNet-B0 | gradcam | 0.822 | 0.386 |
| EfficientNet-B0 | ig | 0.960 | 0.414 |
| EfficientNet-B0 | lrp | 0.584 | 0.418 |
| EfficientNet-B0 | smoothgrad | 0.274 | 0.083 |
| ResNet18 | gradcam | 0.570 | 0.194 |
| ResNet18 | ig | 0.956 | 0.386 |
| ResNet18 | lrp | 0.885 | 0.435 |
| ResNet18 | smoothgrad | 0.112 | 0.060 |
| ViT-B/16 | gradcam | 0.095 | 0.038 |
| ViT-B/16 | ig | 0.954 | 0.396 |
| ViT-B/16 | rollout | 0.878 | 0.246 |
| ViT-B/16 | smoothgrad | 0.894 | 0.378 |

## Faithfulness (subset; > 0 = better than a random pixel order)

| model | method | kind | deletion_faithfulness | insertion_faithfulness |
|---|---|---|---|---|
| DenseNet121 | gradcam | grouped | -0.090 | 0.003 |
| DenseNet121 | gradcam | leaked | -0.145 | 0.067 |
| DenseNet121 | ig | grouped | 0.009 | -0.000 |
| DenseNet121 | ig | leaked | 0.038 | 0.010 |
| DenseNet121 | lrp | grouped | -0.018 | -0.000 |
| DenseNet121 | lrp | leaked | -0.024 | 0.025 |
| DenseNet121 | smoothgrad | grouped | 0.011 | -0.001 |
| DenseNet121 | smoothgrad | leaked | -0.058 | 0.016 |
| EfficientNet-B0 | gradcam | grouped | -0.137 | 0.128 |
| EfficientNet-B0 | gradcam | leaked | -0.200 | 0.039 |
| EfficientNet-B0 | ig | grouped | -0.045 | -0.034 |
| EfficientNet-B0 | ig | leaked | 0.016 | 0.006 |
| EfficientNet-B0 | lrp | grouped | -0.020 | -0.001 |
| EfficientNet-B0 | lrp | leaked | -0.048 | 0.055 |
| EfficientNet-B0 | smoothgrad | grouped | -0.041 | 0.009 |
| EfficientNet-B0 | smoothgrad | leaked | -0.027 | 0.009 |
| ResNet18 | gradcam | grouped | 0.072 | 0.003 |
| ResNet18 | gradcam | leaked | -0.196 | 0.038 |
| ResNet18 | ig | grouped | -0.000 | -0.000 |
| ResNet18 | ig | leaked | 0.016 | -0.014 |
| ResNet18 | lrp | grouped | -0.001 | 0.000 |
| ResNet18 | lrp | leaked | 0.014 | 0.033 |
| ResNet18 | smoothgrad | grouped | -0.010 | -0.002 |
| ResNet18 | smoothgrad | leaked | -0.041 | 0.032 |
| ViT-B/16 | gradcam | grouped | -0.059 | 0.029 |
| ViT-B/16 | gradcam | leaked | -0.065 | 0.043 |
| ViT-B/16 | ig | grouped | 0.021 | 0.014 |
| ViT-B/16 | ig | leaked | 0.077 | 0.028 |
| ViT-B/16 | rollout | grouped | 0.064 | 0.048 |
| ViT-B/16 | rollout | leaked | 0.043 | 0.034 |
| ViT-B/16 | smoothgrad | grouped | 0.018 | -0.003 |
| ViT-B/16 | smoothgrad | leaked | 0.048 | 0.032 |

## Background ablation (scalp, skull, eyes set to the background value)

| model | kind | p_drop | flip_rate |
|---|---|---|---|
| DenseNet121 | grouped | 0.364 | 0.434 |
| DenseNet121 | leaked | 0.412 | 0.422 |
| EfficientNet-B0 | grouped | 0.375 | 0.432 |
| EfficientNet-B0 | leaked | 0.638 | 0.677 |
| ResNet18 | grouped | 0.213 | 0.343 |
| ResNet18 | leaked | 0.612 | 0.616 |
| ViT-B/16 | grouped | 0.240 | 0.293 |
| ViT-B/16 | leaked | 0.399 | 0.419 |

