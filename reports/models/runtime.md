# Paper 1 compute cost (src/runtime.py)

Main runs with metrics.json: 400; with a launch-log wall time: 400.
Main runs, total job wall-clock: 62.6 GPU-hours (one run per GPU).
Learning-rate grid: 120 runs, 8.0 GPU-hours.
Main + grid: 70.6 GPU-hours.

## Per run, median (min-max), by model and protocol

| model | protocol | train min | job wall min | epochs |
|---|---|---|---|---|
| ResNet18 | grouped | 0.9 (0.3-2.9) | 1.0 (0.4-3.0) | 10 (6-18) |
| ResNet18 | leaked | 3.1 (1.5-8.6) | 3.1 (1.6-8.7) | 11 (6-18) |
| DenseNet121 | grouped | 3.6 (1.6-9.7) | 3.7 (1.7-9.8) | 9 (6-19) |
| DenseNet121 | leaked | 12.5 (6.6-23.6) | 12.6 (6.7-23.7) | 9 (7-14) |
| EfficientNet-B0 | grouped | 2.4 (1.2-4.1) | 2.5 (1.3-4.2) | 8 (6-20) |
| EfficientNet-B0 | leaked | 7.5 (3.7-19.7) | 7.6 (3.8-19.9) | 10 (7-18) |
| ViT-B/16 | grouped | 8.3 (3.6-31.2) | 8.6 (3.7-32.0) | 9 (6-20) |
| ViT-B/16 | leaked | 26.5 (15.3-56.4) | 26.7 (15.4-56.5) | 9 (8-12) |
