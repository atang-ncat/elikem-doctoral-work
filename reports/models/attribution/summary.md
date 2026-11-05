Exploratory. 396 held-out slices, 33 subjects (age >= 60, repeat 0 fold 0). Rim = outer 12 px of the head.

| model | rim_area | rim_random | bg_random | rim_grouped | bg_grouped | rim_leaked | bg_leaked | rho_grouped | rho_nan_grouped | rho_leaked | rho_nan_leaked | rim_leaked_minus_grouped | ci_lo | ci_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| densenet121 | 0.328 | 0.315 | 0.449 | 0.274 | 0.358 | 0.327 | 0.387 | 0.557 | 0 | 0.436 | 0 | 0.052 | 0.048 | 0.057 |
| efficientnet_b0 | 0.328 | 0.301 | 0.397 | 0.327 | 0.488 | 0.317 | 0.482 | 0.181 | 0 | 0.153 | 0 | -0.01 | -0.014 | -0.005 |
| resnet18 | 0.328 | 0.303 | 0.42 | 0.339 | 0.504 | 0.321 | 0.408 | 0.151 | 0 | 0.699 | 0 | -0.018 | -0.022 | -0.014 |
| vit_b_16 | 0.328 | 0.296 | 0.572 | 0.403 | 0.272 | 0.397 | 0.276 | -0.654 | 0 | -0.606 | 0 | -0.006 | -0.012 | -0.0 |
