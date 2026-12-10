### Pooled held-out performance, N = 3199 images (95% bootstrap CI, 2000 resamples)

| Model | Accuracy (%) | Macro-F1 (%) | Per-fold macro-F1 (mean ± std) |
| :--- | :---: | :---: | :---: |
| aparnabindu | 83.56 [82.18, 84.87] | 82.21 [80.62, 83.59] | 82.15 ± 1.99 |
| convnext_tiny | 84.31 [83.03, 85.59] | 82.69 [81.13, 84.07] | 82.67 ± 2.34 |
| efficientnet_b1 | 77.49 [75.99, 78.96] | 74.15 [72.38, 75.72] | 74.11 ± 2.40 |
| swin_tiny | 80.15 [78.77, 81.53] | 77.01 [75.35, 78.64] | 77.01 ± 2.11 |
| vit_small | 79.77 [78.37, 81.12] | 77.34 [75.65, 78.87] | 77.40 ± 2.58 |

### Paired comparison against `convnext_tiny`

| Model | Δ macro-F1 (pts) [95% CI] | Δ accuracy (pts) | McNemar b / c | McNemar p | Holm p | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| aparnabindu | -0.48 [-1.88, +0.95] | -0.75 | 173 / 149 | 0.2 | 0.2 | no reliable difference |
| efficientnet_b1 | -8.55 [-10.22, -6.86] | -6.81 | 373 / 155 | 9.34e-22 | 3.74e-21 | worse than reference |
| swin_tiny | -5.68 [-7.25, -4.09] | -4.16 | 286 / 153 | 2.18e-10 | 4.37e-10 | worse than reference |
| vit_small | -5.35 [-6.94, -3.84] | -4.53 | 302 / 157 | 1.22e-11 | 3.67e-11 | worse than reference |

Note: McNemar p-values are Holm-Bonferroni adjusted over the 4 comparison(s) against `convnext_tiny` (family-wise error rate 0.05); the *Holm p* drives the verdict. A real difference needs both a Holm-significant McNemar test and a bootstrap Δ-CI that excludes 0 on the same side.