3236 images, 3109 duplicate clusters (117 clusters with >1 image).

### Cluster-robust paired comparison vs `convnext_tiny`

| Model | Δ macro-F1 (pts) [95% cluster-boot CI] | Δ accuracy (pts) [95% CI] | Discordant clusters b / c | Cluster-perm p | Holm p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| msstat_convnext | +2.00 [+0.77, +3.23] | +1.73 [+0.65, +2.81] | 124 / 180 | 0.0018 | 0.0108 |
| dca_convnext | +1.42 [+0.20, +2.63] | +1.51 [+0.49, +2.59] | 131 / 180 | 0.0065 | 0.0325 |
| gabor_convnext | +1.34 [+0.08, +2.63] | +1.36 [+0.31, +2.43] | 127 / 171 | 0.0139 | 0.0556 |
| convnext_nano | +0.90 [-0.51, +2.27] | +1.21 [-0.06, +2.33] | 153 / 192 | 0.0461 | 0.138 |
| sym_convnext | +1.29 [-0.10, +2.64] | +1.02 [-0.12, +2.20] | 154 / 187 | 0.0931 | 0.186 |
| taxo_convnext | +0.78 [-0.63, +2.19] | +0.93 [-0.25, +2.07] | 168 / 198 | 0.144 | 0.186 |

### Cluster-robust paired comparison vs `msstat_convnext`

| Model | Δ macro-F1 (pts) [95% cluster-boot CI] | Δ accuracy (pts) [95% CI] | Discordant clusters b / c | Cluster-perm p | Holm p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| dca_convnext | -0.59 [-1.78, +0.66] | -0.22 [-1.20, +0.83] | 135 / 128 | 0.723 | 1 |
| gabor_convnext | -0.66 [-1.86, +0.60] | -0.37 [-1.33, +0.71] | 145 / 133 | 0.529 | 1 |
| convnext_nano | -1.11 [-2.31, +0.12] | -0.53 [-1.51, +0.46] | 142 / 125 | 0.338 | 1 |
| sym_convnext | -0.72 [-1.95, +0.59] | -0.71 [-1.75, +0.34] | 158 / 135 | 0.214 | 0.855 |
| taxo_convnext | -1.23 [-2.44, +0.16] | -0.80 [-1.85, +0.31] | 169 / 143 | 0.168 | 0.84 |
| convnext_tiny | -2.00 [-3.23, -0.77] | -1.73 [-2.81, -0.65] | 180 / 124 | 0.0018 | 0.0108 |

b / c: b = reference right & model wrong; c = reference wrong & model right (counts summed over images, but discordances are clustered for the test). Cluster permutation test sign-flips discordant clusters instead of images.
