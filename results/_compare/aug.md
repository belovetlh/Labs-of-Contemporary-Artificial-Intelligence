| experiment | model | params (M) | best val acc (%) | test acc (%) | best epoch | epochs run | train time (min) |
|---|---|---|---|---|---|---|---|
| aug_none | resnet18 | 11.17 | 87.66 | 87.19 | 58 | 60 | 14.5 |
| base_resnet18 | resnet18 | 11.17 | 94.56 | 94.19 | 60 | 60 | 14.2 |
| aug_cutout | resnet18 | 11.17 | 95.20 | 94.75 | 58 | 60 | 14.7 |
| aug_autoaugment | resnet18 | 11.17 | 95.56 | 94.48 | 60 | 60 | 16.4 |
| aug_mixup | resnet18 | 11.17 | 94.54 | 94.58 | 59 | 60 | 14.9 |
| aug_cutmix | resnet18 | 11.17 | 95.14 | 95.01 | 58 | 60 | 14.8 |
