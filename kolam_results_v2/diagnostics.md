# Benchmark diagnostics (tasks 2 & 3)

Pooled over the held-out folds of each model; complete models: aparnabindu, convnext_tiny, efficientnet_b1, swin_tiny, vit_small.

## Calibration, top-2 and Brier (task 3)

| Model | Acc (%) | Top-2 (%) | Macro-F1 (%) | Brier | ECE | MCE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| aparnabindu | 83.56 | 90.18 | 82.21 | 0.2633 | 0.0567 | 0.2350 |
| convnext_tiny | 84.31 | 92.25 | 82.69 | 0.2455 | 0.0573 | 0.3783 |
| efficientnet_b1 | 77.49 | 86.90 | 74.15 | 0.3515 | 0.1128 | 0.2083 |
| swin_tiny | 80.15 | 89.68 | 77.01 | 0.3010 | 0.0632 | 0.1189 |
| vit_small | 79.77 | 90.28 | 77.34 | 0.2967 | 0.0445 | 0.1935 |

### Per-class recall, 95% bootstrap CI (per model)

**aparnabindu**

| Class | Support | Recall | 95% CI |
| :--- | :---: | :---: | :---: |
| butterfly | 104 | 0.779 | [0.702, 0.856] |
| cow | 289 | 0.938 | [0.910, 0.965] |
| creeper | 343 | 0.866 | [0.828, 0.898] |
| elephant | 252 | 0.802 | [0.754, 0.853] |
| fish | 146 | 0.747 | [0.671, 0.815] |
| flower | 512 | 0.779 | [0.742, 0.816] |
| footprint | 290 | 0.834 | [0.790, 0.876] |
| geometric | 290 | 0.766 | [0.714, 0.814] |
| kambi | 145 | 0.669 | [0.586, 0.745] |
| loops | 412 | 0.947 | [0.925, 0.968] |
| om | 105 | 0.762 | [0.676, 0.838] |
| peacock | 311 | 0.910 | [0.878, 0.942] |

**convnext_tiny**

| Class | Support | Recall | 95% CI |
| :--- | :---: | :---: | :---: |
| butterfly | 104 | 0.846 | [0.769, 0.913] |
| cow | 289 | 0.938 | [0.910, 0.965] |
| creeper | 343 | 0.892 | [0.857, 0.921] |
| elephant | 252 | 0.837 | [0.794, 0.885] |
| fish | 146 | 0.801 | [0.733, 0.863] |
| flower | 512 | 0.760 | [0.721, 0.797] |
| footprint | 290 | 0.838 | [0.797, 0.876] |
| geometric | 290 | 0.759 | [0.710, 0.807] |
| kambi | 145 | 0.697 | [0.621, 0.766] |
| loops | 412 | 0.954 | [0.932, 0.973] |
| om | 105 | 0.714 | [0.629, 0.800] |
| peacock | 311 | 0.910 | [0.878, 0.939] |

**efficientnet_b1**

| Class | Support | Recall | 95% CI |
| :--- | :---: | :---: | :---: |
| butterfly | 104 | 0.692 | [0.606, 0.779] |
| cow | 289 | 0.917 | [0.882, 0.948] |
| creeper | 343 | 0.875 | [0.840, 0.910] |
| elephant | 252 | 0.667 | [0.607, 0.726] |
| fish | 146 | 0.610 | [0.527, 0.685] |
| flower | 512 | 0.721 | [0.680, 0.760] |
| footprint | 290 | 0.724 | [0.672, 0.772] |
| geometric | 290 | 0.752 | [0.700, 0.803] |
| kambi | 145 | 0.669 | [0.593, 0.745] |
| loops | 412 | 0.915 | [0.888, 0.942] |
| om | 105 | 0.581 | [0.486, 0.676] |
| peacock | 311 | 0.814 | [0.768, 0.855] |

**swin_tiny**

| Class | Support | Recall | 95% CI |
| :--- | :---: | :---: | :---: |
| butterfly | 104 | 0.731 | [0.644, 0.817] |
| cow | 289 | 0.924 | [0.893, 0.952] |
| creeper | 343 | 0.880 | [0.845, 0.913] |
| elephant | 252 | 0.750 | [0.694, 0.806] |
| fish | 146 | 0.616 | [0.541, 0.692] |
| flower | 512 | 0.750 | [0.711, 0.787] |
| footprint | 290 | 0.831 | [0.786, 0.872] |
| geometric | 290 | 0.728 | [0.676, 0.779] |
| kambi | 145 | 0.628 | [0.552, 0.703] |
| loops | 412 | 0.937 | [0.913, 0.959] |
| om | 105 | 0.562 | [0.467, 0.657] |
| peacock | 311 | 0.862 | [0.823, 0.897] |

**vit_small**

| Class | Support | Recall | 95% CI |
| :--- | :---: | :---: | :---: |
| butterfly | 104 | 0.788 | [0.702, 0.865] |
| cow | 289 | 0.924 | [0.893, 0.955] |
| creeper | 343 | 0.840 | [0.799, 0.878] |
| elephant | 252 | 0.738 | [0.683, 0.790] |
| fish | 146 | 0.616 | [0.534, 0.692] |
| flower | 512 | 0.734 | [0.697, 0.773] |
| footprint | 290 | 0.800 | [0.755, 0.845] |
| geometric | 290 | 0.741 | [0.690, 0.790] |
| kambi | 145 | 0.669 | [0.593, 0.745] |
| loops | 412 | 0.925 | [0.898, 0.949] |
| om | 105 | 0.676 | [0.581, 0.762] |
| peacock | 311 | 0.859 | [0.820, 0.897] |

## Supergroup / taxonomy analysis (task 2)

Supergroups: animal = {butterfly, cow, elephant, fish, peacock}; symbol = {footprint, om}; geometric = {geometric, kambi, loops}; floral = {creeper, flower}

| Model | Top-2 (%) | Errors | Within-group errors | Cross-group errors | Cross (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| aparnabindu | 90.18 | 526 | 142 | 384 | 73.0% |
| convnext_tiny | 92.25 | 502 | 129 | 373 | 74.3% |
| efficientnet_b1 | 86.90 | 720 | 224 | 496 | 68.9% |
| swin_tiny | 89.68 | 635 | 213 | 422 | 66.5% |
| vit_small | 90.28 | 647 | 188 | 459 | 70.9% |

### Supergroup confusion (predicted) - convnext_tiny

| True \ Pred | animal | floral | geometric | symbol | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **animal** | 1029 | 36 | 26 | 11 | 1102 |
| **floral** | 53 | 716 | 71 | 15 | 855 |
| **geometric** | 18 | 68 | 754 | 7 | 847 |
| **symbol** | 16 | 37 | 15 | 327 | 395 |
