### Pooled held-out performance, N = 3236 images (95% bootstrap CI, 2000 resamples)

| Model | Accuracy (%) | Macro-F1 (%) | Per-fold macro-F1 (mean ± std) |
| :--- | :---: | :---: | :---: |
| convnext_nano | 85.29 [84.09, 86.53] | 83.21 [81.68, 84.61] | 83.23 ± 1.59 |
| convnext_tiny | 84.09 [82.76, 85.41] | 82.31 [80.83, 83.76] | 82.28 ± 1.55 |
| convnext_tiny_224 | 83.03 [81.74, 84.27] | 80.39 [78.73, 81.84] | 80.37 ± 2.34 |
| dca_convnext | 85.60 [84.36, 86.84] | 83.72 [82.26, 85.15] | 83.65 ± 1.79 |
| dcam_net | 76.76 [75.25, 78.21] | 73.22 [71.41, 74.98] | 73.21 ± 2.98 |
| efficientnet_b0 | 64.68 [63.07, 66.22] | 59.81 [58.04, 61.49] | 59.72 ± 1.92 |
| efficientnet_b4 | 77.19 [75.71, 78.62] | 73.59 [71.84, 75.23] | 73.58 ± 1.69 |
| gabor_convnext | 85.44 [84.21, 86.65] | 83.65 [82.15, 85.04] | 83.56 ± 1.22 |
| kolam_hybrid | 83.90 [82.66, 85.11] | 82.03 [80.50, 83.38] | 81.99 ± 1.67 |
| msstat_convnext | 85.82 [84.55, 86.96] | 84.31 [82.88, 85.65] | 84.30 ± 2.11 |
| multiscale_dcca | 27.22 [25.62, 28.77] | 21.44 [20.21, 22.65] | 20.88 ± 3.24 |
| sym_convnext | 85.11 [83.87, 86.40] | 83.60 [82.14, 84.98] | 83.49 ± 0.79 |
| taxo_convnext | 85.01 [83.78, 86.22] | 83.09 [81.61, 84.49] | 82.99 ± 1.78 |
| vit_small | 80.28 [78.92, 81.67] | 77.17 [75.48, 78.73] | 77.05 ± 1.33 |

### Paired comparison against `convnext_tiny`

| Model | Δ macro-F1 (pts) [95% CI] | Δ accuracy (pts) | McNemar b / c | McNemar p | Holm p | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| convnext_nano | +0.90 [-0.46, +2.23] | +1.21 | 153 / 192 | 0.0406 | 0.203 | no reliable difference |
| convnext_tiny_224 | -1.92 [-3.40, -0.50] | -1.05 | 208 / 174 | 0.0912 | 0.332 | no reliable difference |
| dca_convnext | +1.42 [+0.19, +2.67] | +1.51 | 131 / 180 | 0.0064 | 0.0448 | better than reference |
| dcam_net | -9.08 [-10.83, -7.34] | -7.32 | 412 / 175 | 5.14e-23 | 5.66e-22 | worse than reference |
| efficientnet_b0 | -22.50 [-24.42, -20.66] | -19.41 | 759 / 131 | 3.42e-108 | 4.1e-107 | worse than reference |
| efficientnet_b4 | -8.72 [-10.47, -7.10] | -6.89 | 385 / 162 | 6.02e-22 | 6.02e-21 | worse than reference |
| gabor_convnext | +1.34 [+0.05, +2.62] | +1.36 | 127 / 171 | 0.0126 | 0.0757 | no reliable difference |
| kolam_hybrid | -0.28 [-1.67, +1.14] | -0.19 | 185 / 179 | 0.793 | 0.793 | no reliable difference |
| msstat_convnext | +2.00 [+0.79, +3.28] | +1.73 | 124 / 180 | 0.00157 | 0.0125 | better than reference |
| multiscale_dcca | -60.86 [-62.67, -58.98] | -56.86 | 1896 / 56 | 0 | 0 | worse than reference |
| sym_convnext | +1.29 [-0.02, +2.67] | +1.02 | 154 / 187 | 0.083 | 0.332 | no reliable difference |
| taxo_convnext | +0.78 [-0.59, +2.26] | +0.93 | 168 / 198 | 0.129 | 0.332 | no reliable difference |
| vit_small | -5.14 [-6.82, -3.53] | -3.80 | 306 / 183 | 2.93e-08 | 2.64e-07 | worse than reference |

Note: McNemar p-values are Holm-Bonferroni adjusted over the 13 comparison(s) against `convnext_tiny` (family-wise error rate 0.05); the *Holm p* drives the verdict. A real difference needs both a Holm-significant McNemar test and a bootstrap Δ-CI that excludes 0 on the same side.