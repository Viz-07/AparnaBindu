### Pooled held-out performance, N = 3236 images (95% bootstrap CI, 2000 resamples)

| Model | Accuracy (%) | Macro-F1 (%) | Per-fold macro-F1 (mean ± std) |
| :--- | :---: | :---: | :---: |
| convnext_nano | 85.29 [84.09, 86.53] | 83.21 [81.68, 84.61] | 83.23 ± 1.59 |
| convnext_tiny | 84.09 [82.76, 85.41] | 82.31 [80.83, 83.76] | 82.28 ± 1.55 |
| dca_convnext | 85.60 [84.36, 86.84] | 83.72 [82.26, 85.15] | 83.65 ± 1.79 |
| gabor_convnext | 85.44 [84.21, 86.65] | 83.65 [82.15, 85.04] | 83.56 ± 1.22 |
| msstat_convnext | 85.82 [84.55, 86.96] | 84.31 [82.88, 85.65] | 84.30 ± 2.11 |
| sym_convnext | 85.11 [83.87, 86.40] | 83.60 [82.14, 84.98] | 83.49 ± 0.79 |
| taxo_convnext | 85.01 [83.78, 86.22] | 83.09 [81.61, 84.49] | 82.99 ± 1.78 |

### Paired comparison against `msstat_convnext`

| Model | Δ macro-F1 (pts) [95% CI] | Δ accuracy (pts) | McNemar b / c | McNemar p | Holm p | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| convnext_nano | -1.11 [-2.29, +0.06] | -0.53 | 142 / 125 | 0.327 | 0.982 | no reliable difference |
| convnext_tiny | -2.00 [-3.28, -0.79] | -1.73 | 180 / 124 | 0.00157 | 0.00939 | worse than reference |
| dca_convnext | -0.59 [-1.71, +0.57] | -0.22 | 135 / 128 | 0.711 | 1 | no reliable difference |
| gabor_convnext | -0.66 [-1.87, +0.51] | -0.37 | 145 / 133 | 0.509 | 1 | no reliable difference |
| sym_convnext | -0.72 [-1.99, +0.55] | -0.71 | 158 / 135 | 0.199 | 0.794 | no reliable difference |
| taxo_convnext | -1.23 [-2.48, +0.04] | -0.80 | 169 / 143 | 0.157 | 0.784 | no reliable difference |

Note: McNemar p-values are Holm-Bonferroni adjusted over the 6 comparison(s) against `msstat_convnext` (family-wise error rate 0.05); the *Holm p* drives the verdict. A real difference needs both a Holm-significant McNemar test and a bootstrap Δ-CI that excludes 0 on the same side.