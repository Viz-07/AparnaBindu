# One Benchmark, Many Operating Points: A Duplicate-Aware 14-Model Evaluation with Calibration, Selective Prediction, and Cross-Model Explainability for Kolam Heritage-Art Classification

**Authors:** [Author names to be inserted]  
**Affiliations:** [Affiliations to be inserted]  
**Corresponding author:** [Name and e-mail to be inserted]

*Manuscript draft prepared for journal submission. Author, affiliation, funding, repository/DOI, and journal-format fields are deliberately left as placeholders for the authors to complete.*

---

## Abstract

Kolam, a Tamil heritage floor-drawing tradition, is a fine-grained visual classification problem: twelve motif classes share line geometry, symmetry, and colour cues, and several classes—notably flower, geometric, and kambi—overlap visually. Prior deep-learning studies report strong accuracy on individual Kolam or rangoli datasets, but single-seed leaderboards do not reveal whether small gains are reliable, how architectures trade accuracy against computational cost and confidence quality, or which failure modes persist across designs. We report a controlled study of fourteen vision architectures on 3,236 Kolam images under a shared nested five-fold protocol in which near-duplicate groups are kept within folds (117 multi-image clusters; 244 images) and the training recipe is fixed. The roster contains six ImageNet-pretrained baselines, two explicitly labelled re-implementations of published Kolam/rangoli networks, five in-house design variants (M1–M5) that add a small domain prior to a ConvNeXt-Tiny anchor, and one ConvNeXt–ViT hybrid. At seed 42, `msstat_convnext` (M2; multi-scale mean/std pooling) is the point-estimate leader (85.81 ± 1.91% mean-fold accuracy; 84.30 ± 2.11% macro-F1) and improves pooled macro-F1 over the anchor by +2.00 points (95% CI +0.79 to +3.28; Holm-adjusted McNemar p = 0.0125), as does `dca_convnext` (+1.42 points; Holm p = 0.0448). However, the other five top-tier models are not reliably distinguishable from M2 (all Holm p ≥ 0.784), and three-seed reruns reverse the ordering (`msstat_convnext` 85.23 ± 1.51%, `dca_convnext` 85.78 ± 0.41%, anchor 85.12 ± 1.15%). Accuracy also does not determine deployment utility: `sym_convnext` (M1) is best calibrated (ECE 0.021), has the lowest selective-prediction AURC (0.0571), and allows 58.3% of images to be auto-accepted at ≥95% cumulative accuracy, whereas the slightly more accurate `dca_convnext` reaches only 5.7% coverage at that target and has a tail-calibration error (MCE) of 0.804; `convnext_nano` dominates the cost–accuracy frontier (85.30% at 14.96 M parameters and 9.54 ms). Errors concentrate in fine-grained floral/geometric/kambi confusions, and 72–75% of errors cross the four human-defined supergroups for strong models. Same-image Grad-CAM and a deduplicated error gallery show qualitatively similar motif localisation across designs and expose likely label ambiguity. The explicitly labelled re-implementations range from −9.1 pooled macro-F1 points (`dcam_net`) to severe degradation (`multiscale_dcca`, 27.24% accuracy). We make no state-of-the-art or direct numerical comparison with results obtained on different Kolam splits; the dataset, duplicate-aware split, and metric suite are evaluation infrastructure, and the contribution is an operating-point map for choosing models under accuracy, cost, calibration, review-budget, and explainability constraints.

**Keywords:** Kolam; rangoli; cultural-heritage image classification; benchmark; calibration; selective prediction; explainable AI; Grad-CAM; ConvNeXt; reproducibility

---

## 1. Introduction

Kolam is a family of auspicious geometric and pictorial floor designs traditionally drawn in Tamil Nadu and elsewhere in South India. Images of Kolam span monochrome line drawings, coloured powder compositions, photographed street decorations, and stylised digital illustrations. For cultural-heritage digitisation, automatic classification can support cataloguing, browsing, and provenance studies, but the visual structure of the domain is demanding. Classes such as *flower*, *geometric*, *kambi*, and *loops* are distinguished by subtle differences in line continuity, symmetry, and motif combinations rather than by a single object silhouette. A floral design can contain a geometric lattice; a *kambi* motif can look like a curled *geometric* pattern; and a *flower* can be rendered with butterfly-like petals. Class frequencies are uneven, with 512 flower images but only 105 *om* and 104 *butterfly* images in our collection. Scraped web images also introduce near-duplicates, resized copies, and occasional label ambiguity.

Recent work has applied deep attention networks to Kolam and rangoli classification. KolamNetV2 (Sasithradevi et al., 2024) introduces an attention-based EfficientNet pipeline, and FestivalNet (Sasithradevi et al., 2025) proposes a multi-scale attention architecture for festival rangoli. These studies establish that convolutional and attention-based models can learn heritage-art categories, but their reported accuracies are obtained on different datasets, label sets, and splits, so the numbers are not directly comparable to one another or to a new evaluation. Moreover, a single held-out accuracy leaderboard leaves several practical questions unanswered. Are small differences between top models larger than fold-to-fold and seed-to-seed variability? Which architecture should be used when inference must be cheap, when confidence must be trustworthy enough to route images to expert review, or when errors must be explainable to cultural-heritage collaborators? Do architecture-specific inductive biases—symmetry, texture statistics, Gabor line filters, attention, or taxonomic output structure—produce a reliable gain on the same protocol, or do they mainly change where and how a model fails?

This paper addresses those questions as an empirical benchmark and design study, not as a claim of a new dataset, metric, or state-of-the-art architecture. We evaluate fourteen vision models under one nested, near-duplicate-aware five-fold protocol with a fixed training recipe and a shared evaluation suite. The roster includes (i) six ImageNet-pretrained baselines spanning ConvNeXt, EfficientNet, and Vision Transformer families; (ii) two explicitly named re-implementations of published Kolam/rangoli networks, built from their published descriptions and labelled `dcam_net` and `multiscale_dcca` rather than with the original names; (iii) five in-house variants, M1–M5, that add one small domain-motivated component to a common ConvNeXt-Tiny anchor; and (iv) one ConvNeXt–ViT hybrid. We use the 12-class, 3,236-image Kolam collection and its duplicate-aware split as evaluation infrastructure and explicitly do not present them as headline contributions. Likewise, paired bootstrap confidence intervals, McNemar tests, calibration metrics, and selective-prediction curves are established tools; our aim is to show what they reveal when applied consistently to this problem.

The study makes four contributions:

1. **A controlled comparative evaluation with statistical and cluster-robust sensitivity.** All fourteen architectures are trained with the same optimizer, schedule, augmentation policy, inner-validation early stopping, and duplicate-aware outer folds. We report per-fold mean ± standard deviation, pooled held-out results, paired bootstrap and McNemar comparisons with Holm correction, and a cluster-robust sensitivity analysis that respects duplicate groups. Under this protocol, only two in-house designs (`msstat_convnext` and `dca_convnext`) reliably exceed the anchor at seed 42, and they do not reliably exceed each other.
2. **Evidence that the seed-42 top tier is a statistical tie and that seed ordering is unstable.** Six models lie within 0.8 accuracy points of one another and have overlapping paired intervals. In three-seed reruns of the anchor and the two leading designs, the rank order reverses across seeds, and the anchor’s own seed swing (84.09% to 86.36%) is larger than most reported single-seed gaps. The practical conclusion is that single-seed ordering in this regime should not drive architecture choice.
3. **A multi-axis operating-point map rather than a single leaderboard.** We quantify parameter count, single-image latency, input resolution, calibration (ECE, MCE, Brier), top-2 accuracy, selective risk–coverage (AURC and coverage at 95% and 90% accuracy targets), and per-class recall. Different models are advantageous for different use cases: `msstat_convnext` for seed-42 accuracy and Brier score; `sym_convnext` for calibration and human-in-the-loop review triage; `convnext_nano` for low-cost deployment; `dca_convnext` for seed stability, with an important overconfidence caveat; and `gabor_convnext` as a close alternative with a line-structure prior.
4. **An error and explainability analysis that connects statistics to failure modes.** Cross-supergroup errors account for 72–75% of errors among strong models, showing that the four-group taxonomy does not structure the residual visual errors. Pooled confusion, per-class recall, t-SNE, same-image Grad-CAM across models, and a cluster-deduplicated confident-error gallery show that residual errors are concentrated among flower, geometric, kambi, butterfly, and loops motifs, that different architectures generally localise the same motif strokes, and that several confident errors are plausible label-ambiguity or multi-motif cases. The two named re-implementations also illustrate how underspecified published architectures can underperform or degrade sharply when ported into a common recipe.

---

## 2. Related work

### 2.1 Kolam and rangoli classification in cultural heritage

Machine learning has become a standard tool for documenting, classifying, and analysing tangible and intangible cultural heritage (Fiorucci et al., 2020). Visual heritage collections pose familiar challenges—limited labelled data, class imbalance, multi-scale ornament, style variation, and noisy web provenance—and Kolam/rangoli imagery adds domain-specific ambiguity because categories are defined by drawn structure and cultural convention rather than by object boundaries.

The closest prior studies are KolamNetV2 (Sasithradevi et al., 2024) and FestivalNet (Sasithradevi et al., 2025). KolamNetV2 combines an EfficientNet-B4 backbone with dense channel attention, parallel spatial/channel attention, and residual channel gates; FestivalNet proposes a multi-scale deep attention architecture trained from scratch for rangoli categories. Both report strong classification results on their own data. We study related architectural ideas as controlled variants on a common ConvNeXt-Tiny anchor in order to ask whether such components help under a shared protocol. We do not include the published accuracies of those papers in our results tables and do not make direct numerical comparisons with them, because the datasets, class counts, and train/test splits differ. Our re-implementations are labelled `dcam_net` and `multiscale_dcca` precisely to avoid implying that they are the published models or official code.

### 2.2 Backbones and domain-motivated inductive biases

ConvNeXt (Liu et al., 2022) modernises the ResNet/ConvNet design with larger depthwise kernels, inverted bottlenecks, LayerNorm, and a transformer-like training recipe, and remains a strong ImageNet-pretrained backbone at moderate scale. EfficientNet (Tan & Le, 2019) scales depth, width, and resolution jointly and offers a compact baseline family. Vision Transformers (Dosovitskiy et al., 2021) model long-range patch interactions with self-attention but typically require large-scale pretraining to compete on small datasets. Attention modules such as CBAM (Woo et al., 2018) recalibrate channel and spatial responses and are often added to heritage classifiers for interpretability and localisation.

Kolam imagery suggests several lightweight domain priors that can be added to a strong backbone without changing the overall training pipeline. Symmetry is a defining property of many Kolam patterns, motivating a Fourier-magnitude symmetry summary (M1, `sym_convnext`). Fine ornament is multi-scale and texture-like, motivating pooled mean/std statistics at several spatial scales (M2, `msstat_convnext`). Line drawings and curves may benefit from fixed Gabor filter responses (M3, `gabor_convnext`). Hierarchical cultural taxonomies could be encoded through a factorised supergroup-to-class head with latent group probabilities (M4, `taxo_convnext`). Attention-based refinement of the last stage can be added with a zero-initialised residual so that the model starts as the anchor (M5, `dca_convnext`). A ConvNeXt–ViT hybrid (`kolam_hybrid`) tests whether adding a small transformer over convolutional tokens improves representation. Because all of these variants share the same anchor and recipe, differences can be interpreted as the effect of the added mechanism under this protocol rather than as an artefact of different training budgets.

### 2.3 Evaluation beyond a single accuracy number

Small single-seed differences between deep models are often unreliable. Benchmark variance can arise from data sampling, weight initialisation, augmentation, and optimisation (Bouthillier et al., 2021), and statistical comparisons should account for the paired nature of predictions made on the same test images (Dietterich, 1998). McNemar’s test (McNemar, 1947) is a natural paired test for discordant correct/incorrect outcomes, and Holm’s procedure (Holm, 1979) controls the family-wise error rate when several models are compared against a reference. Bootstrap intervals (Efron & Tibshirani, 1993) quantify uncertainty in pooled metrics. Duplicate or near-duplicate images can inflate apparent accuracy if copies straddle training and test folds; grouping related images within folds mitigates this leakage, and cluster-robust sensitivity analyses address the residual dependence among test images from the same duplicate group.

Accuracy alone also says little about whether a model’s confidence is trustworthy. Modern neural networks can be miscalibrated (Guo et al., 2017), which matters when downstream users rely on predicted probabilities to triage uncertain images. Expected calibration error (ECE), maximum calibration error (MCE), and the Brier score measure complementary aspects of probabilistic quality. Selective classification—accepting a prediction only when confidence is high and deferring the rest—turns confidence into a review-budget policy (Geifman & El-Yaniv, 2017). Risk–coverage curves and the area under the risk–coverage curve (AURC) compare models by how much error remains at a given coverage, rather than by average accuracy. Finally, Grad-CAM (Selvaraju et al., 2017) and t-SNE (van der Maaten & Hinton, 2008) provide qualitative views of where a model attends and how representations cluster, but they are not substitutes for quantitative evaluation. We use both with explicit caveats.

---

## 3. Materials and methods

### 3.1 Data and duplicate audit

The dataset contains 3,236 images in 12 classes (Table 1; illustrative examples in Figure 1). Class counts range from 104 (`butterfly`) to 512 (`flower`), a 4.9:1 imbalance. Following the cultural semantics of the motifs, we group the classes into four supergroups for error analysis: animal (`butterfly`, `cow`, `elephant`, `fish`, `peacock`; 1,101 images), floral (`creeper`, `flower`; 859), geometric (`geometric`, `kambi`, `loops`; 884), and symbol (`footprint`, `om`; 392). The taxonomy is used descriptively and as the latent output structure of M4; it is not imposed on the other models.

**Table 1. Dataset composition.** Supergroup assignments are used only for the error analysis and for M4’s hierarchical head. Percentages are rounded and may sum to 100.0% within rounding.

| Class | Supergroup | Images | Share |
|:---|:---|---:|---:|
| butterfly | animal | 104 | 3.2% |
| cow | animal | 288 | 8.9% |
| creeper | floral | 347 | 10.7% |
| elephant | animal | 252 | 7.8% |
| fish | animal | 146 | 4.5% |
| flower | floral | 512 | 15.8% |
| footprint | symbol | 287 | 8.9% |
| geometric | geometric | 290 | 9.0% |
| kambi | geometric | 145 | 4.5% |
| loops | geometric | 449 | 13.9% |
| om | symbol | 105 | 3.2% |
| peacock | animal | 311 | 9.6% |
| **Total** | **4 supergroups** | **3,236** | **100.0%** |

![Figure 1](figures/fig_dataset_examples.png)

**Figure 1. Illustrative examples of the twelve Kolam classes.** One image per class (the first image in lexicographic order, shown unmodified) with class support and supergroup in the title. The collection includes line drawings, coloured powder designs, photographs of floor decorations, and stylised illustrations. Images from the full collection are shown for orientation only; quantitative evaluation uses the held-out folds.

Because web-sourced images include re-uploads, resized copies, crops, and mirrored duplicates, we constructed near-duplicate groups before splitting. Each image was converted to a 32×32 grayscale thumbnail and L2-normalised. Pairwise cosine similarity was computed against both the original and horizontally flipped thumbnails. A single-linkage pass at cosine similarity ≥ 0.98 produced candidate groups. Single linkage at a fixed threshold can chain visually different thin-line motifs through intermediate images, so any group that spanned more than one class label was re-clustered at a stricter cosine threshold of ≥ 0.995; weak cross-class links were released as singletons, and the resulting grouping was checked for remaining cross-class groups. The final grouping contains 3,109 clusters: 2,992 singletons, 107 pairs, and 10 triples. Thus 117 multi-image clusters contain 244 images (7.5% of the collection), and no final cluster spans more than one class. The grouping file has SHA-256 `5252161b53e3b50392bfc6d72ce392f80bbb7151c0a2c40a637740d4674ed438`; the dataset fingerprint is `f1bf61ca11e5`.

Outer splits use stratified grouped five-fold cross-validation (`StratifiedGroupKFold`, seed 42, shuffled) so that every duplicate cluster lies entirely within one training or test partition. Fold test sizes are 637, 643, 658, 652, and 646 images. For each outer fold, approximately 15% of the outer-training partition is held out as an inner validation set for early stopping and checkpoint selection. The outer test fold is never used for model selection or early stopping and is evaluated once with the selected checkpoint. Because the pooled held-out evaluation still contains multiple images from the 117 duplicate clusters, image-level paired tests treat those images as independent; we therefore repeat the key paired comparisons with cluster-robust bootstrap and permutation procedures (Section 3.4).

### 3.2 Training and evaluation protocol

All models were trained with the same recipe on a single NVIDIA Tesla T4 GPU. Images were resized so that the longest side matched the model’s input resolution (380 px for most models; 224 px for `convnext_tiny_224`, `efficientnet_b0`, and `multiscale_dcca`; 384 px for `vit_small`), padded to a square with zero fill, and normalised with ImageNet mean and standard deviation. No crop was applied at evaluation, so the full motif remained visible. Pretrained weights were initialised from ImageNet-1K (Deng et al., 2009).

Training augmentation was class-aware and shared by all models. Four policies were used: (i) animal motifs (`peacock`, `elephant`, `cow`): horizontal flip with probability 0.5, rotation up to 8°, mild affine scale/translation, and photometric/noise/blur perturbations; (ii) oriented symbols (`om`, `footprint`): no horizontal flip, rotation up to 3°, mild affine and brightness/contrast changes, and noise/blur; (iii) symmetric patterns (`geometric`, `flower`, `creeper`, `loops`, `kambi`): horizontal flip 0.5, vertical flip 0.3, rotation up to 20°, affine scale 0.85–1.15 and translation ±10%, and photometric/noise/blur variations; (iv) bilateral motifs (`butterfly`, `fish`): horizontal flip 0.5, rotation up to 12°, mild affine and photometric/noise/blur variations. The same policy was applied to every architecture; no per-model augmentation tuning was performed.

Every model used class-balanced cross-entropy loss with label smoothing 0.1 (Szegedy et al., 2016; Müller et al., 2019), AdamW optimisation (Loshchilov & Hutter, 2019; weight decay 0.05), base learning rate 5 × 10⁻⁵, and a 5× learning-rate multiplier for the classification head. A one-epoch linear warmup from 0.1× to the base rate was followed by cosine annealing to 10⁻⁷ (Loshchilov & Hutter, 2017). Models were trained for at most 30 epochs with batch size 32, head dropout 0.2 (Srivastava et al., 2014), drop-path 0.1 (Huang et al., 2016; the hybrid retains its internal transformer dropout), and automatic mixed precision on CUDA. Early stopping monitored inner-validation macro-F1 with patience 6 and a minimum improvement of 0.5 points; the checkpoint with the best inner-validation macro-F1 was retained. Pretrained baselines and in-house variants used ImageNet-pretrained initialisations; `multiscale_dcca` was trained from scratch because it re-implements a from-scratch design. The outer test folds were predicted once per model and saved with labels, probabilities, logits, penultimate features, and test indices for paired analysis. Full software versions were Python 3.13.18, PyTorch 2.14.1+cu130, torchvision 0.29.1, timm 1.0.31, scikit-learn 1.6.1, NumPy 2.4.6, and Pillow 13.0.0.

### 3.3 Models

Table 2 summarises the fourteen-model roster. The anchor is `convnext_tiny` at 380 px. A resolution control (`convnext_tiny_224`) uses the same architecture at 224 px. Baselines cover ConvNeXt-Nano, EfficientNet-B0/B4, and ViT-Small. The two re-implementations are based on published descriptions rather than official code: `dcam_net` re-creates the KolamNetV2 layout with a pretrained EfficientNet-B4 backbone, channel gates, two dense attention modules, and a parallel spatial/channel attention block; `multiscale_dcca` re-creates the FestivalNet layout with fused MBConv stages and multi-stage dense channel attention, trained from scratch. Where published descriptions were ambiguous (for example, dense-block growth rate and layer count, the lack of a decoder in the KolamNetV2 figures, and the prose-versus-figure stage grouping and fusion-kernel choice for FestivalNet), we followed the published figures and tables where available and recorded each implementation choice. The re-implementations use our shared recipe and input sizes, not the original training schedules, so they are tests of portability under a common protocol, not reproductions of the published experiments.

The five in-house variants all start from the same ImageNet-pretrained ConvNeXt-Tiny backbone and add one mechanism. M1 (`sym_convnext`) concatenates the pooled backbone feature with a 128-dimensional embedding of a compact Fourier/reflection symmetry vector (64 FFT bins). M2 (`msstat_convnext`) projects the last spatial feature map to 256 channels and computes mean and standard deviation statistics over spatial grids at scales 1, 2, and 3, concatenating them into a 7,168-dimensional feature vector. M3 (`gabor_convnext`) applies a fixed bank of 8 orientations × 3 scales of 15×15 Gabor filters to the grayscale input, pools the absolute responses to 4×4, and embeds them through a 128-dimensional branch. M4 (`taxo_convnext`) replaces the flat classifier with a factorised hierarchical head: a four-group log-probability plus a group-conditional class log-probability, combined by log-sum-exp to produce twelve class logits. M5 (`dca_convnext`) applies CBAM-style channel and spatial attention to the last spatial stage with a scalar zero-initialised residual parameter, so the model is exactly the anchor at initialisation and learns how much attention refinement to add. `kolam_hybrid` combines the ConvNeXt-Tiny backbone with a two-layer, six-head ViT-style transformer over the 11×11 spatial token grid, with a classification head. All in-house variants retain the same early-stopping, augmentation, and optimizer protocol as the anchor.

**Table 2. Fourteen-model roster.** Resolution is the input size used for training and evaluation. Latency is reported in the benchmark table; parameter counts are for the full classifier. “Re-impl.” denotes an explicitly labelled re-implementation of a published architecture, not the original model or official code.

| Model | Group | Mechanism / inductive bias | Res. | Params (M) |
|:---|:---|:---|---:|---:|
| `convnext_tiny` | baseline (anchor) | ConvNeXt-Tiny, ImageNet-pretrained | 380 | 27.83 |
| `convnext_tiny_224` | baseline (resolution control) | Same anchor at 224 px | 224 | 27.83 |
| `convnext_nano` | baseline | ConvNeXt-Nano, ImageNet-pretrained | 380 | 14.96 |
| `efficientnet_b0` | baseline | EfficientNet-B0, ImageNet-pretrained | 224 | 4.02 |
| `efficientnet_b4` | baseline | EfficientNet-B4, ImageNet-pretrained | 380 | 17.57 |
| `vit_small` | baseline | ViT-Small/16, ImageNet-pretrained | 384 | 21.82 |
| `multiscale_dcca` | re-impl. (FestivalNet layout) | MBConv + multi-stage dense channel attention; from scratch | 224 | 9.12 |
| `dcam_net` | re-impl. (KolamNetV2 layout) | EfficientNet-B4 + channel gates + dense attention + parallel attention | 380 | 19.95 |
| `sym_convnext` | in-house M1 | ConvNeXt-Tiny + Fourier/reflection symmetry branch | 380 | 27.86 |
| `msstat_convnext` | in-house M2 | ConvNeXt-Tiny + multi-scale mean/std texture statistics | 380 | 28.12 |
| `gabor_convnext` | in-house M3 | ConvNeXt-Tiny + fixed 8-orientation Gabor line branch | 380 | 27.90 |
| `taxo_convnext` | in-house M4 | ConvNeXt-Tiny + hierarchical supergroup→class head | 380 | 27.86 |
| `dca_convnext` | in-house M5 | ConvNeXt-Tiny + CBAM attention with zero-init residual | 380 | 27.91 |
| `kolam_hybrid` | hybrid | ConvNeXt-Tiny backbone + 2-layer ViT over 11×11 tokens | 380 | 32.04 |

### 3.4 Statistical analysis, calibration, selective prediction, and explainability

**Accuracy and paired comparisons.** For each model we report per-fold mean ± sample standard deviation over the five held-out folds for accuracy and macro-F1, and pooled held-out metrics over all N = 3,236 images (each image predicted exactly once). For paired model comparisons we use pooled predictions on the same images. The difference in pooled macro-F1 is accompanied by a 95% percentile bootstrap confidence interval from 2,000 resamples of images. We also apply the exact McNemar test to the paired discordant outcomes and adjust p-values with Holm’s step-down procedure within each pre-specified comparison family: 13 models versus `convnext_tiny`, and six comparator models versus `msstat_convnext` (the anchor plus the other five top-tier models). A difference is called reliable only if the Holm-adjusted McNemar p-value is below 0.05 and the bootstrap interval excludes zero on the same side; otherwise we report “no reliable difference” rather than asserting equivalence.

**Cluster-robust sensitivity.** To account for residual dependence within duplicate clusters, we repeat the paired comparisons using cluster-level bootstrap intervals and a cluster sign-flip permutation test on discordant clusters, with Holm adjustment within the same comparison families. We report these as sensitivity analyses alongside the image-level results, not as a separate dataset.

**Seed stability.** Because a five-fold protocol with one training seed still gives only one random initialisation per fold, we reran three models—the anchor `convnext_tiny`, the seed-42 leader `msstat_convnext`, and the runner-up `dca_convnext`—with two additional seeds (7 and 21), producing three complete five-fold runs per model. The other eleven models were evaluated at seed 42 only. This subset was chosen as a pragmatic follow-up to the seed-42 ranking, not as an exhaustive multi-seed study; the three-seed results should be read as evidence of instability, not as definitive estimates for all fourteen models.

**Calibration and top-2 accuracy.** For pooled held-out probabilities we compute mean confidence, Brier score (multiclass sum of squared probability errors), top-2 accuracy, expected calibration error (ECE), and maximum calibration error (MCE). ECE and MCE use 15 equal-width confidence bins over [0, 1]; ECE is the support-weighted mean absolute gap between accuracy and mean confidence across bins, and MCE is the maximum such gap over non-empty bins. Reliability curves are plotted for the seven focus models (the five top-tier models in the main table plus the anchor and the hybrid; M4 is included in the appendix tables). Calibration is evaluated out of the box, without temperature scaling or other post-hoc recalibration.

**Selective prediction and review budgets.** Using maximum softmax probability as the confidence score, we sort pooled held-out images from most to least confident. At coverage c (the fraction of images accepted), risk is the error rate among accepted images. We summarise the risk–coverage curve by AURC (the mean risk over all coverage prefixes) and by coverage at target accuracy 95% and 90%. Coverage at target t is the largest prefix of the confidence-ranked list whose cumulative accuracy is at least t; it is a simple, model-agnostic triage rule, not a proposed new method. A larger value means more images can be auto-accepted while meeting the same accuracy target, leaving fewer for human review.

**Per-class and error structure.** Per-class recall is computed on pooled held-out predictions with Wilson 95% score intervals (Wilson, 1927). We report the top confusion pairs as a percentage of each model’s errors, the fraction of errors that cross supergroups, and the distribution of predictions. Penultimate features are visualised with t-SNE (perplexity 30, PCA initialisation, random seed 0) for the anchor and M2.

**Explainability and failure cases.** Grad-CAM maps are computed from the last spatial stage of each model with respect to its own predicted class, ReLU-rectified, normalised, and overlaid on the same held-out images for every model in two groups. The fold-1 group compares `convnext_tiny`, `msstat_convnext`, and `kolam_hybrid`; the fold-4 group compares `sym_convnext`, `taxo_convnext`, `dca_convnext`, `gabor_convnext`, and `convnext_nano`. The exact image list is recorded in the accompanying table. For branch-based models, the standard last-stage CAM reflects the backbone contribution and does not isolate the symmetry or Gabor branch; we therefore treat the maps as qualitative illustrations, not faithfulness measurements. We additionally show the eight highest-confidence errors of `msstat_convnext`, deduplicated by duplicate cluster, to inspect residual label ambiguity.

---

## 4. Results

### 4.1 Overall accuracy and paired comparisons

Table 3 reports the main ten-model table (the anchor, the 224-px resolution control, the remaining baselines, the hybrid, and M1/M2/M3/M5). The complete fourteen-model results, including M4 (`taxo_convnext`), `efficientnet_b0`, `dcam_net`, and `multiscale_dcca`, are given in Appendix Table A1. At seed 42, the point-estimate leader is `msstat_convnext` with 85.81 ± 1.91% mean-fold accuracy and 84.30 ± 2.11% mean-fold macro-F1; its pooled held-out accuracy is 85.82% and pooled macro-F1 is 84.31%. `dca_convnext` is second (85.59 ± 1.26% accuracy; 83.65 ± 1.79% macro-F1), followed closely by `gabor_convnext` (85.43 ± 1.11%; 83.56 ± 1.22%), `convnext_nano` (85.30 ± 1.13%; 83.23 ± 1.59%), and `sym_convnext` (85.10 ± 0.22%; 83.49 ± 0.79%). In the full appendix table, `taxo_convnext` (85.01 ± 1.44%; 82.99 ± 1.78%) is only 0.80 accuracy points below M2. The five in-house variants therefore lie within 0.80 accuracy points of one another (85.01–85.81%) and 0.92–1.72 points above the anchor. The anchor `convnext_tiny` reaches 84.09 ± 1.86% accuracy and 82.28 ± 1.55% macro-F1.

**Table 3. Main held-out benchmark (per-fold mean ± standard deviation over five folds).** Models are sorted by mean accuracy. Accuracy and macro-F1 are percentages. Parameters are in millions (M); latency is single-image forward-pass time in milliseconds on a Tesla T4 at the stated resolution. The top six models by accuracy (`msstat_convnext`, `dca_convnext`, `gabor_convnext`, `convnext_nano`, `sym_convnext`, and appendix-reported `taxo_convnext`) form a statistical tier: none of the other five is reliably distinguishable from `msstat_convnext` in paired tests (Table 4). `convnext_tiny_224` is the 224-px resolution control for the anchor.

| Model | Role | Res. | Params (M) | Latency (ms) | Accuracy (%) | Macro-F1 (%) |
|:---|:---|---:|---:|---:|---:|---:|
| `msstat_convnext` | M2 | 380 | 28.12 | 13.32 | **85.81 ± 1.91** | **84.30 ± 2.11** |
| `dca_convnext` | M5 | 380 | 27.91 | 12.53 | 85.59 ± 1.26 | 83.65 ± 1.79 |
| `gabor_convnext` | M3 | 380 | 27.90 | 12.08 | 85.43 ± 1.11 | 83.56 ± 1.22 |
| `convnext_nano` | baseline | 380 | 14.96 | 9.54 | 85.30 ± 1.13 | 83.23 ± 1.59 |
| `sym_convnext` | M1 | 380 | 27.86 | 12.05 | 85.10 ± 0.22 | 83.49 ± 0.79 |
| `convnext_tiny` | anchor baseline | 380 | 27.83 | 12.18 | 84.09 ± 1.86 | 82.28 ± 1.55 |
| `kolam_hybrid` | hybrid | 380 | 32.04 | 12.78 | 83.90 ± 1.83 | 81.99 ± 1.67 |
| `convnext_tiny_224` | resolution control | 224 | 27.83 | 6.77 | 83.02 ± 2.25 | 80.37 ± 2.34 |
| `vit_small` | baseline | 384 | 21.82 | 13.50 | 80.28 ± 1.37 | 77.05 ± 1.33 |
| `efficientnet_b4` | baseline | 380 | 17.57 | 16.83 | 77.18 ± 1.64 | 73.58 ± 1.69 |

Table 4 makes the central point of the accuracy analysis explicit. Relative to `convnext_tiny`, only `msstat_convnext` (+2.00 pooled macro-F1 points; 95% CI +0.79 to +3.28; Holm p = 0.0125) and `dca_convnext` (+1.42 points; 95% CI +0.19 to +2.67; Holm p = 0.0448) achieve a reliable improvement under the pre-specified criterion. `gabor_convnext` (+1.34 points; Holm p = 0.0757) and `sym_convnext` (+1.29 points; Holm p = 0.332) have positive point estimates, but their confidence intervals include zero or their Holm-adjusted tests do not reach 0.05. The 224-px anchor has a negative point estimate and a bootstrap interval excluding zero (−1.92 points), yet the McNemar test does not meet the adjusted threshold (Holm p = 0.332); we therefore classify it as no reliable difference rather than claiming resolution has no effect. The weak baselines (`vit_small`, `efficientnet_b4`) are reliably worse than the anchor, and the re-implementations are discussed in Section 4.2.

When the other five top-tier models are compared directly with M2, every paired confidence interval includes zero and every Holm-adjusted p-value is at least 0.784; only the anchor `convnext_tiny` is significantly worse than M2 (Holm p = 0.0094; Table 4). The cluster-robust sensitivity analysis reaches the same qualitative conclusion: versus the anchor, M2 (+2.00 points, 95% cluster-bootstrap CI +0.77 to +3.23; Holm p = 0.0108) and M5 (+1.42, +0.20 to +2.63; Holm p = 0.0325) remain significant, M3 is borderline (+1.34, +0.08 to +2.63; Holm p = 0.0556), and the remaining comparisons are non-significant; versus M2, all top-tier models remain non-significant (Holm p ≥ 0.84) while the anchor is worse (Holm p = 0.0108). The data support a top-tier tie, not a unique winner. “No reliable difference” is not an equivalence claim: the intervals are wide enough to include modest advantages for several designs.

**Table 4. Paired comparisons on pooled held-out predictions (N = 3,236).** Δ is the pooled macro-F1 difference in percentage points with a 95% bootstrap confidence interval (2,000 image resamples). Holm p is adjusted within the comparison family (13 models vs `convnext_tiny`; the anchor plus the other five top-tier models vs `msstat_convnext`). A verdict of better/worse requires both a Holm p < 0.05 and a bootstrap interval excluding zero on the same side. Cells marked “—” were not part of the pre-specified comparison family. `taxo_convnext` is included because it belongs to the top-tier tie even though it is tabulated in the appendix for space. The full 13-model table vs the anchor is Appendix Table A2.

| Model | Δ macro-F1 vs `convnext_tiny` [95% CI] | Holm p | Verdict vs anchor | Δ macro-F1 vs `msstat_convnext` [95% CI] | Holm p | Verdict vs M2 |
|:---|:---:|---:|:---|:---:|---:|:---|
| `msstat_convnext` | +2.00 [+0.79, +3.28] | 0.0125 | better | — | — | — |
| `dca_convnext` | +1.42 [+0.19, +2.67] | 0.0448 | better | −0.59 [−1.71, +0.57] | 1.00 | no reliable difference |
| `gabor_convnext` | +1.34 [+0.05, +2.62] | 0.0757 | no reliable difference | −0.66 [−1.87, +0.51] | 1.00 | no reliable difference |
| `convnext_nano` | +0.90 [−0.46, +2.23] | 0.203 | no reliable difference | −1.11 [−2.29, +0.06] | 0.982 | no reliable difference |
| `sym_convnext` | +1.29 [−0.02, +2.67] | 0.332 | no reliable difference | −0.72 [−1.99, +0.55] | 0.794 | no reliable difference |
| `taxo_convnext` | +0.78 [−0.59, +2.26] | 0.332 | no reliable difference | −1.23 [−2.48, +0.04] | 0.784 | no reliable difference |
| `kolam_hybrid` | −0.28 [−1.67, +1.14] | 0.793 | no reliable difference | — | — | — |
| `convnext_tiny_224` | −1.92 [−3.40, −0.50] | 0.332 | no reliable difference | — | — | — |
| `vit_small` | −5.14 [−6.82, −3.53] | 2.64 × 10⁻⁷ | worse | — | — | — |
| `efficientnet_b4` | −8.72 [−10.47, −7.10] | 6.02 × 10⁻²¹ | worse | — | — | — |

The re-implementations and the smallest baseline show the widest separation from the anchor (Appendix Table A2). `dcam_net` reaches 76.74 ± 2.67% accuracy and 73.21 ± 2.98% macro-F1, −9.08 pooled macro-F1 points below the anchor (Holm p = 5.66 × 10⁻²²), and is also the slowest model (25.93 ms). `efficientnet_b0` reaches 64.69 ± 1.19% accuracy, −22.50 points (Holm p = 4.1 × 10⁻¹⁰⁷). `multiscale_dcca` reaches only 27.24 ± 3.29% accuracy and 20.88 ± 3.24% mean-fold macro-F1 (−60.86 points; Holm p ≈ 0), with near-zero recall for fish (0.0%), elephant (2.0%), flower (5.3%), and butterfly (9.6%). Its predictions are not confined to three classes—it emits all twelve labels—but are heavily skewed toward kambi (18.8% of predictions), creeper (17.0%), peacock (12.8%), and loops (11.4%), while fish is predicted for only 0.7% of images. These are results of our shared-recipe re-implementations, not estimates of the original published models’ performance.

### 4.2 Cost, resolution, and seed stability

Accuracy differences of one or two points matter differently depending on computational budget. Figure 2 plots mean held-out accuracy against parameter count and marks the parameter–accuracy Pareto frontier. `convnext_nano` defines the low-cost frontier: it reaches 85.30 ± 1.13% accuracy and 83.23 ± 1.59% macro-F1 with 14.96 M parameters and 9.54 ms single-image latency, corresponding to pooled paired gains of +1.21 accuracy points and +0.90 macro-F1 points over the 27.83 M anchor while using 46% fewer parameters and 22% lower latency. `msstat_convnext` is the high-accuracy end of the frontier at 28.12 M parameters (85.81%). Most other 27–28 M variants are dominated in parameter–accuracy space by `convnext_nano`. Reducing the anchor’s input to 224 px (`convnext_tiny_224`) lowers latency to 6.77 ms—the fastest forward pass in the roster, ahead of `efficientnet_b0` at 8.24 ms—but costs 1.07 accuracy points and 1.91 macro-F1 points relative to the 380-px anchor (per-fold means). The comparison indicates that resolution reduction is not a free substitute for an efficient architecture: `convnext_nano` at 380 px is both more accurate and substantially cheaper in parameters than the 224-px anchor, while `efficientnet_b0` (4.02 M, 8.24 ms) reaches only 64.69% accuracy. Latency is a single-image forward-pass measurement on one T4 and excludes preprocessing, batching, and deployment optimisations; it is intended for relative architecture comparison, not production benchmarking.

![Figure 2](figures/fig_pareto_cost_accuracy.png)

**Figure 2. Parameter–accuracy trade-off and Pareto frontier.** Mean held-out accuracy over five folds versus parameter count for all fourteen models. The dashed step line is the Pareto frontier (maximum accuracy for a given parameter budget). `convnext_nano` (14.96 M, 85.30%) defines the cost-efficient frontier; `msstat_convnext` (28.12 M, 85.81%) is the highest-accuracy point. The M-designs cluster around 27–28 M parameters. Latency and resolution are reported in Table 3 and Appendix Table A1.

Single-seed fold variance is also large relative to the observed gaps. The smallest per-fold accuracy standard deviation in the top tier is `sym_convnext` at 0.22 points, and the largest is `msstat_convnext` at 1.91 points; the anchor’s is 1.86 points. Those fold-level standard deviations describe variation across different test folds, not variation across training seeds, so we additionally reran the anchor, M2, and M5 with seeds 7 and 21 (Table 5; Figure 3). The seed effect is large enough to reorder the leaderboard. At seed 42 the order is `msstat_convnext` (85.81%) > `dca_convnext` (85.59%) > anchor (84.09%). At seed 7 the order becomes `msstat_convnext` (86.37%) > anchor (86.36%) > `dca_convnext` (85.51%), with M2 and the anchor separated by only 0.01 points. At seed 21 the order reverses further: `dca_convnext` (86.25%) > anchor (84.91%) > `msstat_convnext` (83.52%). Across three seeds, `dca_convnext` is by far the most stable (accuracy 85.78 ± 0.41%, macro-F1 83.79 ± 0.32%), while `msstat_convnext` (85.23 ± 1.51%; 83.71 ± 1.66%) and the anchor (85.12 ± 1.15%; 83.54 ± 1.24%) have overlapping distributions. The anchor’s own seed range is 2.27 accuracy points (86.36 − 84.09), larger than the seed-42 pooled M2–anchor accuracy gap of 1.73 points and of the same order as the gap between most top-tier models. A single-seed ranking at this scale is therefore not a reliable basis for declaring a design winner.

**Table 5. Multi-seed accuracy and macro-F1 for three models (per-fold mean values over five held-out folds for each seed; mean ± sample standard deviation across the three seeds).** The remaining eleven models were evaluated only at seed 42. Seed 42 per-fold standard deviations are shown in Table 3.

| Model | Seed 42 acc / F1 | Seed 7 acc / F1 | Seed 21 acc / F1 | 3-seed acc (mean ± sd) | 3-seed F1 (mean ± sd) |
|:---|:---:|:---:|:---:|---:|---:|
| `msstat_convnext` | 85.81 / 84.30 | 86.37 / 84.99 | 83.52 / 81.83 | 85.23 ± 1.51 | 83.71 ± 1.66 |
| `dca_convnext` | 85.59 / 83.65 | 85.51 / 83.56 | 86.25 / 84.15 | **85.78 ± 0.41** | **83.79 ± 0.32** |
| `convnext_tiny` | 84.09 / 82.28 | 86.36 / 84.76 | 84.91 / 83.59 | 85.12 ± 1.15 | 83.54 ± 1.24 |

![Figure 3](figures/fig_seed_stability.png)

**Figure 3. Seed sensitivity of the anchor, `dca_convnext`, and `msstat_convnext`.** Accuracy (left) and macro-F1 (right) across seeds 42, 7, and 21 (per-fold mean values over five held-out folds; exact values in Table 5). Dotted horizontal lines mark each model’s three-seed mean. The ordering of the three models reverses across seeds; `dca_convnext` has the smallest seed-to-seed spread. The y-axes are zoomed to the observed range (no zero baseline) to make the crossings visible.

### 4.3 Per-class behaviour, confusion, and error structure

Pooled per-class recall (Figure 4) shows a consistent difficulty ordering across the seven focus models. Averaged over these models, the hardest classes are om (mean recall 69.0%, range 59.0–75.2%) and kambi (69.2%, 62.8–74.5%), followed by geometric (77.7%, 73.8–84.5%), flower (78.7%, 71.9–83.4%), butterfly (78.7%, 74.0–86.5%), and fish (80.6%, 77.4–85.6%). The easiest are cow (95.0%), loops (94.0%), peacock (90.5%), and creeper (89.1%). Kambi is the lowest-recall class for five of the seven focus models; the exceptions are the anchor and `kolam_hybrid`, where om is lowest. Across all thirteen non-collapsed models, recall never exceeds 75.2% for om or 74.5% for kambi—the anchor itself has the highest kambi recall (74.5%). The confidence intervals are wide for small classes such as butterfly (n = 104), om (n = 105), and kambi (n = 145), so small per-class differences between models should not be over-interpreted.

![Figure 4](figures/fig_per_class_recall.png)

**Figure 4. Per-class recall with 95% Wilson confidence intervals for the seven focus models.** Pooled held-out predictions over all five folds. Classes are ordered along the x-axis by mean recall across the seven models (hardest at left). Om and kambi are the hardest classes on average; cow and loops are the easiest.

M2’s advantage over the anchor is not uniform across classes (Figure 5). Relative to `convnext_tiny`, `msstat_convnext` improves recall most on butterfly (+7.7 points), flower (+7.6), om (+5.7), and elephant (+4.4), while losing at most 2.1 points on geometric (−2.1), kambi (−2.1), and fish (−1.4); the remaining classes differ by at most 1.3 points (loops +1.3; the rest within ±0.7). This pattern is correlational and based on one seed, but it is consistent with the design intent of multi-scale statistics: motifs composed of many small repeated elements or fine texture (flower petals, butterfly wings, om curls) may benefit from aggregated mean/std cues that are less sensitive to exact spatial arrangement. The classes where M2 loses slightly are compact geometric/line-continuation classes whose cues may be disrupted by global statistics.

![Figure 5](figures/fig_delta_recall_msstat_vs_tiny.png)

**Figure 5. Per-class recall difference between `msstat_convnext` and the anchor `convnext_tiny`** (percentage points, pooled held-out predictions). Positive values indicate higher recall for M2. Gains concentrate on butterfly, flower, om, and elephant; changes on other classes are within ±2.1 points.

The confusion matrices in Figure 6 explain where the remaining errors go. For the anchor, the largest error flows are flower→kambi (45 images; 8.7% of anchor errors), flower→geometric (42; 8.2%), geometric→flower (31; 6.0%), and smaller flows among elephant/cow, footprint→creeper, geometric/kambi, and kambi/loops. For `msstat_convnext`, the largest flows are geometric→flower (35; 7.6% of its errors), flower→geometric (26; 5.7%), flower→kambi (24; 5.2%), footprint→creeper (19; 4.1%), kambi→flower (16; 3.5%), flower→peacock (14; 3.1%), and geometric→kambi (14; 3.1%). M2 reduces the anchor’s dominant flower→kambi flow but still confuses the same floral–geometric–kambi neighbourhood. The top confusion pairs for the other focus models follow the same pattern (listed in `tables/confusion_pairs.md`): geometric→flower is the single largest error flow for `dca_convnext`, `gabor_convnext`, `convnext_nano`, and `sym_convnext`; flower→kambi is largest for the anchor; flower→geometric is largest for `kolam_hybrid`. Footprint→creeper is a persistent confusion across all seven focus models (14–21 images per model), likely reflecting the visual similarity between clustered footprint motifs and creepers. Elephant/cow and butterfly/flower are secondary animal/floral confusions.

![Figure 6](figures/fig_confusion_pooled.png)

**Figure 6. Row-normalised pooled confusion matrices for the anchor `convnext_tiny` (left) and `msstat_convnext` (right).** Rows are true classes and columns are predicted classes; each cell is the fraction of that true class predicted as the column class, pooled over all five held-out folds. The two models share a hard floral–geometric–kambi confusion structure.

The four-supergroup taxonomy does not capture these errors (Figure 7). Across all fourteen models, 66.1–75.1% of errors cross a supergroup boundary; among the strong models the range is 71.8–75.1% (`gabor_convnext` 71.8%, `kolam_hybrid` 72.2%, `taxo_convnext` 72.2%, `sym_convnext` 73.0%, anchor 73.2%, `msstat_convnext` 74.3%, `convnext_nano` 75.0%, `dca_convnext` 75.1%). The hierarchical-head model M4 does not reduce cross-group errors relative to other strong models (72.2%); if anything, its supervisory taxonomy does not align with the dominant visual confusions. The taxonomy remains useful for browsing and reporting, but it is not a good proxy for the model’s error geometry. t-SNE of penultimate features (Figure 8) shows many class-pure local clusters for both models together with scattered points and mixed neighbourhoods, especially among floral, geometric, kambi, and butterfly images. The embedding is qualitative and should not be read as a quantitative separability measure or as evidence that one model’s representation is uniformly more separable.

![Figure 7](figures/fig_cross_supergroup_errors.png)

**Figure 7. Fraction of errors that cross a human-defined supergroup boundary for all fourteen models.** Supergroups are animal, floral, geometric, and symbol (Table 1). Even the best models make roughly three-quarters of their errors across supergroup boundaries, showing that the four-group taxonomy does not structure the residual errors.

![Figure 8](figures/fig_tsne_compare.png)

**Figure 8. t-SNE of penultimate features for the anchor `convnext_tiny` (left) and `msstat_convnext` (right).** Pooled held-out features from all five folds; perplexity 30, PCA initialisation, random seed 0. Both embeddings show class-pure local clusters alongside mixed neighbourhoods among flower, geometric, kambi, and butterfly points. t-SNE is an illustrative, non-metric visualisation.

### 4.4 Calibration and selective prediction

Table 6 and Figure 9 show that calibration quality is not ordered in the same way as accuracy. `sym_convnext` has the best ECE among the focus models (0.0210) and the best top-2 accuracy (92.99%), and `msstat_convnext` has the lowest Brier score (0.2292), while `gabor_convnext` (ECE 0.0491), `convnext_nano` (0.0604), and the anchor (0.0609) are intermediate. `dca_convnext` has a low ECE (0.0418) but a very large MCE (0.8038), indicating that its low average calibration error masks a confidence bin with an approximately 80-point gap between mean confidence and accuracy. `kolam_hybrid` shows a similar pattern (ECE 0.0464, MCE 0.8139). M2’s ECE (0.0674) is the highest among the seven focus models even though its Brier score and accuracy are the best; the reliability plot shows why—its confidence–accuracy gap is spread across bins rather than eliminated. In short, ECE, MCE, Brier, top-2 accuracy, and mean confidence each expose a different aspect of probabilistic behaviour.

**Table 6. Calibration and selective prediction for the seven focus models.** Acc is pooled held-out accuracy; Top-2 and calibration metrics are computed on pooled held-out probabilities. ECE/MCE use 15 equal-width bins; Brier is multiclass. AURC is the area under the risk–coverage curve using maximum softmax confidence. Coverage@95%/90% is the largest prefix accepted while maintaining at least 95%/90% cumulative accuracy; the number of auto-accepted images at the 95% target is in parentheses. Bold marks the best value in each column among these models.

| Model | Acc (%) | Top-2 (%) | Brier | ECE | MCE | AURC | Cov@95% (n) | Cov@90% | Mean conf. |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `msstat_convnext` | 85.82 | 92.34 | **0.2292** | 0.0674 | **0.1595** | 0.0605 | 54.9 (1,777) | **90.0** | 0.796 |
| `dca_convnext` | 85.60 | 92.09 | 0.2331 | 0.0418 | 0.8038 | 0.0714 | 5.7 (185) | 89.5 | 0.859 |
| `gabor_convnext` | 85.44 | 92.06 | 0.2330 | 0.0491 | 0.2261 | 0.0614 | 51.1 (1,653) | 89.2 | 0.860 |
| `convnext_nano` | 85.29 | 92.52 | 0.2356 | 0.0604 | 0.2637 | 0.0628 | 51.5 (1,664) | 88.4 | 0.797 |
| `sym_convnext` | 85.11 | **92.99** | 0.2351 | **0.0210** | 0.2551 | **0.0571** | **58.3 (1,886)** | 87.4 | 0.838 |
| `convnext_tiny` | 84.09 | 92.68 | 0.2432 | 0.0609 | 0.3123 | 0.0654 | 41.4 (1,340) | 86.5 | 0.790 |
| `kolam_hybrid` | 83.90 | 91.63 | 0.2502 | 0.0464 | 0.8139 | 0.0636 | 46.6 (1,508) | 85.1 | 0.814 |

![Figure 9](figures/fig_calibration.png)

**Figure 9. Reliability and calibration diagnostics for the seven focus models.** Left: reliability curves (mean confidence versus empirical accuracy in 15 equal-width bins). Right: ECE and Brier score bars. `sym_convnext` has the lowest ECE; `msstat_convnext` has the lowest Brier score; `dca_convnext` and `kolam_hybrid` have low ECE but large tail miscalibration (MCE > 0.80, Table 6).

Selective prediction turns these confidence properties into a concrete review-budget decision (Figure 10; Table 6). On AURC, `sym_convnext` is best (0.0571), followed by `msstat_convnext` (0.0605) and `gabor_convnext` (0.0614); the anchor is 0.0654. At the stringent 95% cumulative-accuracy target, `sym_convnext` can auto-accept 58.3% of the held-out images (1,886 of 3,236), compared with 54.9% for `msstat_convnext` (1,777), 51.5% for `convnext_nano` (1,664), 51.1% for `gabor_convnext` (1,653), 41.4% for the anchor (1,340), and only 5.7% for `dca_convnext` (185). The `dca_convnext` result is the clearest illustration that accuracy is not selective quality: it is 0.49 accuracy points above `sym_convnext` and 1.51 points above the anchor, yet its high-confidence region is overconfident and fails the 95% cumulative target after fewer than 200 images. At the looser 90% target, the ordering changes again: `msstat_convnext` reaches 90.0% coverage (about 2,913 auto-accepted images), slightly ahead of `dca_convnext` (89.5%), `gabor_convnext` (89.2%), and `convnext_nano` (88.4%), while `sym_convnext` reaches 87.4%. Thus the best model depends on whether the cataloguing workflow prioritises maximum automatic coverage at a strict 95% target (M1), maximum coverage at a 90% target (M2), or low-cost throughput (Nano). The analysis uses raw max-softmax confidence with no post-hoc recalibration; temperature scaling or a dedicated deferral policy might change these operating points and is left for future work.

![Figure 10](figures/fig_risk_coverage.png)

**Figure 10. Risk–coverage curves using maximum softmax confidence for the seven focus models.** Error rate among accepted images versus coverage (fraction auto-accepted), with the dotted line marking 5% error (95% accuracy). Lower curves are better. `sym_convnext` has the lowest AURC and the largest coverage at 95% accuracy; `dca_convnext` is visibly poor in the high-accuracy regime despite its strong average accuracy.

### 4.5 Explainability and failure cases

Same-image Grad-CAM across models in the fold-1 group (Figure 11) and fold-4 group (Figure 12) shows broadly similar qualitative attention. On correctly classified butterfly, geometric, kambi, and om examples, all models concentrate on motif strokes or petal/loop outlines rather than on the paper or floor background. Differences in emphasis are visible: on several examples the `msstat_convnext` and `gabor_convnext` maps cover more of the repeated motif, the `sym_convnext` maps are often more focal, and the anchor and `kolam_hybrid` maps are broadly similar to each other. These are qualitative observations from a small number of held-out images; no deletion/insertion faithfulness metric was computed, and for branch-based models the last-stage CAM reflects the backbone contribution only. The practical point is that the top-tier accuracy tie is accompanied by broadly similar qualitative localisation, not by one design “looking at” fundamentally different evidence.

![Figure 11](figures/fig_gradcam_fold1.png)

**Figure 11. Same-image Grad-CAM for the fold-1 group (`convnext_tiny`, `msstat_convnext`, `kolam_hybrid`).** Each column is one held-out fold-1 image; the top row shows the original image, and subsequent rows show the Grad-CAM overlay for each model’s own predicted class. The five example images are, from left to right, a butterfly, a flower, a geometric motif, a kambi motif, and an om symbol. The flower example is confidently misclassified as kambi (0.95–0.98) by all three models; the other four are classified correctly. The exact image list, predictions, and confidences are recorded in `tables/gradcam_chosen_images.csv`.

![Figure 12](figures/fig_gradcam_fold4.png)

**Figure 12. Same-image Grad-CAM for the fold-4 group (`sym_convnext`, `taxo_convnext`, `dca_convnext`, `gabor_convnext`, `convnext_nano`).** Layout is as in Figure 11, with the five fold-4 example images (butterfly, geometric, kambi, om, peacock). Four images are correctly classified by all five models; on the peacock example, `sym_convnext` and `taxo_convnext` predict flower with low confidence (0.38 and 0.45), while `dca_convnext`, `gabor_convnext`, and `convnext_nano` predict kambi with high-to-moderate confidence (0.98, 0.97, and 0.61). The exact image list is recorded in `tables/gradcam_chosen_images.csv`.

The shared error on `flower/kolam_0354.jpg` is informative. All three fold-1 models mislabel it as kambi with high confidence (0.954–0.985), and all three CAMs highlight petal and border motifs rather than the background. Because the error is shared across different architectures and the localisation is plausible, it is more consistent with label ambiguity or a multi-motif image than with a unique failure of one model. The fold-4 peacock example shows the opposite pattern: all models make an error, but they disagree on the predicted class, and the two lower-confidence predictions (`sym_convnext` and `taxo_convnext`) are the ones that a confidence threshold would most readily defer. Calibration differences therefore affect not only average scores but also which individual cases are routed to review, which is exactly what selective prediction quantifies.

Figure 13 shows the eight highest-confidence errors of `msstat_convnext`, deduplicated by duplicate cluster. Their confidences range from 0.960 to 0.985. The errors are not random: several flowers are predicted as kambi or butterfly, loops are predicted as butterfly or kambi, and geometric motifs are predicted as kambi or butterfly. These are precisely the class pairs that dominate the confusion matrices. Some cases may be genuinely mislabelled in the scraped dataset; others may contain multiple motifs that fit more than one single-label class. We did not re-adjudicate labels, so we present the gallery as a diagnostic of residual ambiguity and as a qualitative guide for future dataset curation, not as a corrected test set.

![Figure 13](figures/fig_misclass_gallery.png)

**Figure 13. Confident held-out errors of `msstat_convnext` (top eight, deduplicated by duplicate cluster).** Each panel shows the true class, predicted class, and maximum softmax confidence. Confident errors involve flower, loops, geometric, and butterfly source images confused mainly with kambi, butterfly, flower, and loops, suggesting a mixture of genuine visual confusion and possible label ambiguity. The exact image list is recorded in `tables/misclass_gallery_msstat.csv`.

---

## 5. Discussion

### 5.1 From a leaderboard to an operating-point map

The main empirical finding is that the seed-42 leaderboard is not a single winner but a tier of closely spaced models with different strengths. `msstat_convnext` is the point-estimate leader at seed 42 and has the best Brier score and 90%-target coverage, but it is not distinguishable from five other designs and its three-seed mean is slightly below `dca_convnext` with a wider spread. `dca_convnext` is the most seed-stable model in the three-seed subset and is significantly better than the anchor, but its raw-confidence triage is poor because of overconfidence. `sym_convnext` does not lead on accuracy, yet it is best calibrated (ECE 0.021), best on top-2 accuracy (92.99%) and selective AURC (0.0571), and allows the most images to be auto-accepted at 95% accuracy. `convnext_nano` is the clear efficiency choice, improving on the anchor while using 46% fewer parameters and 22% less latency, and it also has competitive selective coverage at 95% (51.5%). `gabor_convnext` is a close runner-up whose line-structure prior gives the best loop recall (95.1%) and strong selective performance (51.1% at 95%), although its pooled gain over the anchor is not Holm-significant. The hybrid `kolam_hybrid` does not improve accuracy and costs more parameters; its value would be in token-level attention analysis rather than raw performance.

Table 7 translates these results into a conditional guide. The table is deliberately framed around use cases rather than a universal ranking. In a real digitisation project, the cost of an error, the availability of expert reviewers, the deployment hardware, and the need for explainable outputs may matter more than a 0.5-point accuracy difference that is within seed noise. The table also highlights why a single model choice can be suboptimal: choosing `dca_convnext` for maximum seed stability is reasonable for a stable baseline, but using its raw confidence for triage would be a mistake; choosing `sym_convnext` for triage sacrifices some point accuracy and per-class recall but gains a much larger review budget; choosing `convnext_nano` for edge deployment forgoes a small amount of top-end accuracy for a large reduction in parameters and latency.

**Table 7. Conditional operating-point guide derived from the study.** Recommendations are conditional on the evidence in this dataset and protocol; they are not universal deployment prescriptions. “Seed-42” refers to the main five-fold run; “3-seed” refers to the subset rerun.

| Priority / use case | Best-supported choice | Evidence in this study | Main caveat |
|:---|:---|:---|:---|
| Highest seed-42 point accuracy and Brier score | `msstat_convnext` (M2) | 85.81% acc; 84.30% macro-F1; pooled 85.82%/84.31%; best Brier 0.2292; best 90%-target coverage 90.0% | Statistical-tier tie with five other models; 3-seed mean 85.23 ± 1.51%; ECE 0.0674; loses slightly on geometric/kambi/fish |
| Calibration and human-in-the-loop triage at a strict 95% target | `sym_convnext` (M1) | Best ECE 0.0210, top-2 92.99%, AURC 0.0571, coverage@95 58.3% (1,886 images) | Lower overall accuracy than M2; coverage@90 drops to 87.4%; per-class kambi/om recall lower than M2 |
| Stable performance across training seeds / conservative baseline | `dca_convnext` (M5) | 3-seed accuracy sd 0.41 points; significant gain over anchor at seed 42; 85.59% acc | Overconfident raw confidence: MCE 0.8038; coverage@95 only 5.7%; would need recalibration or a different deferral score |
| Low-cost / edge / high-throughput deployment | `convnext_nano` | 85.30% acc at 14.96 M / 9.54 ms; Pareto frontier; +1.21 points over anchor with 46% fewer parameters | Not the best calibration (ECE 0.0604) or hardest-class recall; still single-seed |
| Line-drawing / heritage-sketch emphasis | `gabor_convnext` (M3) | 85.43% acc; best loops recall 95.1%; coverage@95 51.1%; close to anchor and top tier | Pooled gain vs anchor not Holm-significant (p = 0.0757); 380-px input; branch-specific CAM not isolated |
| Taxonomy-aware browsing / hierarchical labels | `taxo_convnext` (M4) | Top-tier accuracy 85.01%; native supergroup→class output | Does not reduce cross-supergroup errors relative to other strong models (72.2%); coverage@95 only 8.0% |
| Research on token-level attention / hybrid models | `kolam_hybrid` | ConvNeXt–ViT hybrid with attention rollout design; 83.90% acc | Below anchor (no reliable difference), 32.04 M parameters, not a performance win |
| Reproducing published Kolam/rangoli architectures | `dcam_net`, `multiscale_dcca` | Explicit shared-recipe re-implementations; `dcam_net` 76.74%, `multiscale_dcca` 27.24% | Not official code/weights; architecture descriptions are underspecified; results cannot be attributed to the original models |

### 5.2 What the domain priors did—and did not—buy

All five in-house variants were built by adding a small mechanism to the same ConvNeXt-Tiny anchor. At seed 42 every variant improved the pooled macro-F1 point estimate over the anchor: M2 +2.00, M5 +1.42, M3 +1.34, M1 +1.29, and M4 +0.78 points. Only M2 and M5 pass the pre-specified significance rule, and M3 is close behind (Holm p = 0.0556); with cluster-robust tests the same two remain significant and M3 remains borderline. The modest effect sizes and the seed flips argue against a strong claim that any single added prior is uniquely necessary. Instead, the different additions change different properties: M2 improves accuracy/Brier and recall on multi-component floral and symbol classes; M1 improves calibration and top-2/selective performance; M3 emphasizes line structure and loop recall; M5 is the most seed-stable; M4 gives hierarchical outputs but does not reduce cross-group confusion. This is a more nuanced and, we think, more useful result than a claim of a new state of the art: small domain priors can be helpful, but their benefits are operating-point-specific and should be evaluated with paired statistics, multi-seed reruns, calibration, and per-class error analysis.

The Grad-CAM comparison reinforces this interpretation. Across different architectures, the maps highlight similar motif strokes; architectural differences appear more in breadth of emphasis than in a completely different focus. The shared confident error on a flower image across three models also suggests that some residual errors are not explained by model capacity or attention mechanism but by label ambiguity or multi-motif content. That is a dataset-curation problem as much as a modelling problem. A practical implication is that heritage cataloguing systems should combine a strong classifier with an expert-review workflow, calibration checks, and clear documentation of ambiguous categories, rather than treating the classifier’s label as ground truth.

### 5.3 Reproducibility observations on re-implementations

The two named re-implementations `dcam_net` and `multiscale_dcca` were built from published descriptions and run under the same recipe as every other model. Their results—`dcam_net` at 76.74% accuracy (−9.08 macro-F1 points vs the anchor) and `multiscale_dcca` at 27.24% accuracy with severe class-wise degradation—are a cautionary observation about portability, not an accusation about the original papers. Published architecture descriptions can leave important details unspecified: the exact number of attention blocks, growth rates, normalisation choices, the presence or absence of a decoder, training schedule, input resolution, and class definition. In our implementation, `dcam_net` used the published figure/table structure with an EfficientNet-B4 backbone at 380 px and our shared recipe, whereas the original design used 13 classes and 224-px inputs; `multiscale_dcca` followed the published figure’s four two-block stages, used the parallel spatial/channel attention form for unspecified dual attention, and was trained from scratch with our shared recipe rather than the original Adam schedule at 256 px. Any of these choices could materially affect performance. The honest conclusion is that under a common protocol and without official code/weights, an architecture’s published accuracy is not a portable baseline; reproducing a heritage model requires releasing code, weights, split manifests, and preprocessing details. Our re-implementations are clearly labelled and should not be cited as measurements of the original models.

### 5.4 Practical workflow implications

For a digitisation project with a human review team, the selective-prediction results suggest a concrete workflow. If the team can tolerate 5% error on automatically accepted images, `sym_convnext` can auto-accept about 58% of images, leaving about 42% for review; `msstat_convnext` auto-accepts about 55%; the anchor about 41%; and `dca_convnext` only about 6% unless its confidence is recalibrated or a different uncertainty score is used. If the team can tolerate 10% error, `msstat_convnext` can auto-accept about 90% and refer roughly 10% for review. These figures are attained with a simple max-softmax threshold and no retraining or calibration; they are not guarantees for a new dataset, but they show how the same benchmark can be translated into review-budget planning. The choice of operating point should be made before deployment in consultation with domain experts, and the confidence threshold should be validated on a held-out site-specific sample. Future work should test temperature scaling, conformal prediction or deep ensembles, out-of-distribution detection for non-Kolam images, and multi-label classification for images containing several motifs. The model roster also suggests a two-tier deployment pattern: `convnext_nano` as a fast first-pass filter and a more accurate or better-calibrated model as a second opinion on uncertain images.

---

## 6. Limitations

Several limitations qualify the conclusions.

1. **Single dataset and provenance.** The study uses one 3,236-image scraped collection from one label space (12 classes) and one cultural domain. The images vary in style, lighting, background, and source quality, but there is no independent external test set from another region, time period, or collection. Generalisation to other Kolam styles, festival rangoli, or newly photographed motifs is unknown. The imbalance (104–512 images per class) and noisy web provenance also limit precision on small classes; per-class confidence intervals for butterfly, om, and kambi are wide.
2. **Residual label ambiguity.** The duplicate audit removed or isolated near-duplicate groups and found no remaining cross-class clusters, but it cannot detect semantic label errors or multi-motif images. The confident error gallery and the shared flower→kambi error indicate that some held-out images are plausibly mislabelled or contain features of multiple classes. We did not re-adjudicate labels, so ceilings on single-label accuracy are likely underestimated.
3. **Limited multi-seed evidence.** Only three of fourteen models were rerun with two additional seeds (3 seeds × 5 folds each). The other eleven models are single-seed estimates, and the three-seed subset was selected after seeing the seed-42 ranking. The seed instability we document is therefore sufficient to invalidate strong single-seed ranking claims for the three models tested, but it does not provide multi-seed variance estimates for every model or a formal equivalence test for the top tier.
4. **Statistical scope.** Image-level McNemar and bootstrap tests assume independent images; the cluster-robust sensitivity analysis accounts for the 117 duplicate clusters, but other forms of dependence (same artist, same source page, near-duplicates below the audit threshold) may remain. “No reliable difference” means the data do not support a difference at the pre-specified error rate; it is not proof of equivalence. The tests do not adjust for multiple comparisons across all exploratory diagnostics (per-class recalls, calibration metrics, etc.), which are descriptive. The accuracy ceiling and class-wise results are based on pooled predictions and may vary with fold composition.
5. **Hardware and latency scope.** Latency was measured for single-image forward passes on one Tesla T4 with fixed software versions; it excludes preprocessing, data loading, batching, mixed-precision deployment, quantization, and energy consumption. The 224/380/384 resolution differences are part of each model’s operating point, so parameter count alone does not determine actual cost.
6. **Calibration and selective prediction scope.** Calibration was evaluated out of the box with 15-bin ECE/MCE and max-softmax confidence; no temperature scaling, label smoothing removal, ensembles, or conformal methods were tested. The review-budget analysis assumes the held-out labels are correct and that accepted images require no review. Coverage at a target is a simple retrospective prefix rule; it is not a guarantee under distribution shift or on a new site.
7. **Qualitative explainability.** Grad-CAM is computed from the last spatial stage and shows where the backbone is sensitive for the predicted class. It is not a faithfulness metric; deletion/insertion or perturbation tests were not run. For M1 and M3, the added symmetry or Gabor branches are not isolated by the last-stage CAM, so the maps do not fully explain those models’ decisions. t-SNE is also qualitative and depends on perplexity and optimisation. The misclassification gallery is selected by confidence and deduplicated by cluster; it is illustrative, not a random sample of errors.
8. **Re-implementation scope.** `dcam_net` and `multiscale_dcca` are re-implementations based on published descriptions, not official code or weights. Architecture ambiguities and the shared training recipe mean their results cannot be used to judge the original published models. We include them to document portability under our protocol and to make the label distinction explicit.

---

## 7. Conclusion

A fourteen-model benchmark on 3,236 Kolam images under a shared, near-duplicate-aware five-fold protocol yields a clear but deliberately modest conclusion. At seed 42, `msstat_convnext` (M2; multi-scale mean/std pooling) is the point-estimate leader at 85.81% accuracy and 84.30% macro-F1, and it reliably beats the ConvNeXt-Tiny anchor in paired tests; `dca_convnext` (M5) also reliably beats the anchor and is the most seed-stable of the rerun models. But the top six models form a statistical tier (none of the other five is reliably distinguishable from M2), the rank order flips across three seeds, and the anchor’s own seed swing is comparable to the reported gains. Accuracy is therefore only one coordinate of model quality. `sym_convnext` (M1) is the best-calibrated and best triage model, allowing 58.3% of images to be auto-accepted at a 95% cumulative-accuracy target; `convnext_nano` is the cost–accuracy frontier model at 14.96 M parameters and 9.54 ms; `dca_convnext` is stable across seeds yet poorly selective under raw max-softmax confidence; `gabor_convnext` is a close line-structure alternative. Residual errors concentrate in floral/geometric/kambi confusions shared across architectures, cut across the four human-defined supergroups, and include plausible label-ambiguity cases. The two explicitly labelled re-implementations of published Kolam/rangoli designs range from −9 macro-F1 points to severe degradation under our shared recipe, underscoring the need for official code, weights, and complete protocol reporting. We do not claim a new state of the art, a new dataset, or a new metric; the contribution is an empirical operating-point map that helps practitioners and researchers choose and interpret Kolam heritage-art classifiers beyond a single accuracy number.

---

## Statements

**Ethics statement.** The study uses publicly accessible images of Kolam/rangoli designs and does not involve human participants, personal data, or animal subjects. Cultural-heritage images may carry attribution and reuse restrictions from their original creators and platforms; users of the dataset and models should respect source licences, attribute motifs and artists where known, and avoid treating model predictions as authoritative cultural classifications. The misclassification examples are shown for research diagnosis only.

**Data and code availability.** The image collection, duplicate-group mapping, split manifests, per-fold predictions, trained checkpoints, and analysis scripts are archived at `[repository URL / DOI to be inserted]`. The key manifests include the dataset fingerprint `f1bf61ca11e5`, the duplicate-group SHA-256 `5252161b53e3b50392bfc6d72ce392f80bbb7151c0a2c40a637740d4674ed438`, and per-fold held-out index hashes recorded in the benchmark manifest.

**Author contributions.** [To be completed: conceptualisation, data curation, methodology, software, formal analysis, writing—original draft, writing—review and editing, supervision, funding acquisition.]

**Funding.** [To be completed.]

**Competing interests.** The authors declare no competing interests. [To be confirmed by the authors.]

**Use of generative AI.** [To be completed according to the target journal’s policy.]

---

## References

Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Mohammadi Sepahvand, N., Raff, E., Madan, K., Voleti, V., Ebrahimi Kahou, S., Pal, C., & Vincent, P. (2021). Accounting for variance in machine learning benchmarks. *Proceedings of Machine Learning and Systems (MLSys)*, 3, 747–769. arXiv:2103.03098.

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 248–255. doi:10.1109/CVPR.2009.5206848.

Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. *Neural Computation*, 10(7), 1895–1923. doi:10.1162/089976698300017197.

Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. *International Conference on Learning Representations (ICLR)*. arXiv:2010.11929.

Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall/CRC.

Fiorucci, M., Khoroshiltseva, M., Pontil, M., Traviglia, A., Del Bue, A., & James, S. (2020). Machine learning for cultural heritage: A survey. *Pattern Recognition Letters*, 133, 102–108. doi:10.1016/j.patrec.2020.02.017.

Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural networks. *Advances in Neural Information Processing Systems (NeurIPS)*. arXiv:1705.08500.

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. *International Conference on Machine Learning (ICML)*, PMLR 70, 1321–1330.

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.

Huang, G., Sun, Y., Liu, Z., Sedra, D., & Weinberger, K. Q. (2016). Deep networks with stochastic depth. *European Conference on Computer Vision (ECCV)*, LNCS 9908, 646–661. doi:10.1007/978-3-319-46493-0_39.

Liu, Z., Mao, H., Wu, C.-Y., Feichtenhofer, C., Darrell, T., & Xie, S. (2022). A ConvNet for the 2020s. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 11976–11986. doi:10.1109/CVPR52688.2022.01167.

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *International Conference on Learning Representations (ICLR)*. arXiv:1608.03983.

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations (ICLR)*. arXiv:1711.05101.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157. doi:10.1007/BF02295996.

Müller, R., Kornblith, S., & Hinton, G. (2019). When does label smoothing help? *Advances in Neural Information Processing Systems (NeurIPS)*. arXiv:1906.02629.

Sasithradevi, A., Sabarinathan, Shoba, S., Mohamed Mansoor Roomi, S., & Prakash, P. (2024). KolamNetV2: Efficient attention-based deep learning network for Tamil heritage art-Kolam classification. *Heritage Science*, 12, 60. doi:10.1186/s40494-024-01167-8.

Sasithradevi, A., Sabari Nathan, Mohamed Mansoor Roomi, S., & Prakash, P. (2025). FestivalNet: A deep learning architecture to classify the Indian heritage art-rangoli. *npj Heritage Science*, 13, 687. doi:10.1038/s40494-025-02229-1.

Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *IEEE International Conference on Computer Vision (ICCV)*, 618–626. doi:10.1109/ICCV.2017.74.

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929–1958.

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the inception architecture for computer vision. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2818–2826. doi:10.1109/CVPR.2016.308.

Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *International Conference on Machine Learning (ICML)*, PMLR 97, 6105–6114.

van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *Journal of Machine Learning Research*, 9, 2579–2605.

Wilson, E. B. (1927). Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, 22(158), 209–212. doi:10.1080/01621459.1927.10502953.

Woo, S., Park, J., Lee, J.-Y., & Kweon, I. S. (2018). CBAM: Convolutional block attention module. *European Conference on Computer Vision (ECCV)*, LNCS 11211, 3–19. doi:10.1007/978-3-030-01234-2_1.

---

## Appendix A. Full tables

### A.1 Full fourteen-model benchmark

**Table A1. Complete benchmark results for all fourteen models.** Mean ± standard deviation over the five held-out folds for accuracy and macro-F1, with pooled held-out values (N = 3,236) in the adjacent columns. Latency is single-image forward-pass time on a Tesla T4. Models are sorted by mean accuracy.

| Model | Role | Res. | Params (M) | Latency (ms) | Per-fold acc. (%) | Per-fold macro-F1 (%) | Pooled acc. (%) | Pooled macro-F1 (%) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| `msstat_convnext` | M2 | 380 | 28.12 | 13.32 | 85.81 ± 1.91 | 84.30 ± 2.11 | 85.82 | 84.31 |
| `dca_convnext` | M5 | 380 | 27.91 | 12.53 | 85.59 ± 1.26 | 83.65 ± 1.79 | 85.60 | 83.72 |
| `gabor_convnext` | M3 | 380 | 27.90 | 12.08 | 85.43 ± 1.11 | 83.56 ± 1.22 | 85.44 | 83.65 |
| `convnext_nano` | baseline | 380 | 14.96 | 9.54 | 85.30 ± 1.13 | 83.23 ± 1.59 | 85.29 | 83.21 |
| `sym_convnext` | M1 | 380 | 27.86 | 12.05 | 85.10 ± 0.22 | 83.49 ± 0.79 | 85.11 | 83.60 |
| `taxo_convnext` | M4 | 380 | 27.86 | 12.85 | 85.01 ± 1.44 | 82.99 ± 1.78 | 85.01 | 83.09 |
| `convnext_tiny` | anchor | 380 | 27.83 | 12.18 | 84.09 ± 1.86 | 82.28 ± 1.55 | 84.09 | 82.31 |
| `kolam_hybrid` | hybrid | 380 | 32.04 | 12.78 | 83.90 ± 1.83 | 81.99 ± 1.67 | 83.90 | 82.03 |
| `convnext_tiny_224` | resolution control | 224 | 27.83 | 6.77 | 83.02 ± 2.25 | 80.37 ± 2.34 | 83.03 | 80.39 |
| `vit_small` | baseline | 384 | 21.82 | 13.50 | 80.28 ± 1.37 | 77.05 ± 1.33 | 80.28 | 77.17 |
| `efficientnet_b4` | baseline | 380 | 17.57 | 16.83 | 77.18 ± 1.64 | 73.58 ± 1.69 | 77.19 | 73.59 |
| `dcam_net` | re-impl. | 380 | 19.95 | 25.93 | 76.74 ± 2.67 | 73.21 ± 2.98 | 76.76 | 73.22 |
| `efficientnet_b0` | baseline | 224 | 4.02 | 8.24 | 64.69 ± 1.19 | 59.72 ± 1.92 | 64.68 | 59.81 |
| `multiscale_dcca` | re-impl. | 224 | 9.12 | 16.13 | 27.24 ± 3.29 | 20.88 ± 3.24 | 27.22 | 21.44 |

### A.2 Full paired comparisons against the anchor

**Table A2. Full paired comparisons against `convnext_tiny` (13 models; pooled held-out predictions, N = 3,236).** Δ accuracy and Δ macro-F1 are in percentage points with 95% bootstrap confidence intervals (2,000 image resamples). McNemar b/c are counts of discordant images (b = anchor correct and model wrong; c = anchor wrong and model correct). Holm p is adjusted over the 13 comparisons. A verdict of better/worse requires both Holm p < 0.05 and a bootstrap interval excluding zero on the same side.

| Model | Δ macro-F1 [95% CI] | Δ accuracy | McNemar b / c | Holm p | Verdict |
|:---|:---:|---:|:---:|---:|:---|
| `convnext_nano` | +0.90 [−0.46, +2.23] | +1.21 | 153 / 192 | 0.203 | no reliable difference |
| `convnext_tiny_224` | −1.92 [−3.40, −0.50] | −1.05 | 208 / 174 | 0.332 | no reliable difference |
| `dca_convnext` | +1.42 [+0.19, +2.67] | +1.51 | 131 / 180 | 0.0448 | better |
| `dcam_net` | −9.08 [−10.83, −7.34] | −7.32 | 412 / 175 | 5.66 × 10⁻²² | worse |
| `efficientnet_b0` | −22.50 [−24.42, −20.66] | −19.41 | 759 / 131 | 4.10 × 10⁻¹⁰⁷ | worse |
| `efficientnet_b4` | −8.72 [−10.47, −7.10] | −6.89 | 385 / 162 | 6.02 × 10⁻²¹ | worse |
| `gabor_convnext` | +1.34 [+0.05, +2.62] | +1.36 | 127 / 171 | 0.0757 | no reliable difference |
| `kolam_hybrid` | −0.28 [−1.67, +1.14] | −0.19 | 185 / 179 | 0.793 | no reliable difference |
| `msstat_convnext` | +2.00 [+0.79, +3.28] | +1.73 | 124 / 180 | 0.0125 | better |
| `multiscale_dcca` | −60.86 [−62.67, −58.98] | −56.86 | 1896 / 56 | ≈ 0 | worse |
| `sym_convnext` | +1.29 [−0.02, +2.67] | +1.02 | 154 / 187 | 0.332 | no reliable difference |
| `taxo_convnext` | +0.78 [−0.59, +2.26] | +0.93 | 168 / 198 | 0.332 | no reliable difference |
| `vit_small` | −5.14 [−6.82, −3.53] | −3.80 | 306 / 183 | 2.64 × 10⁻⁷ | worse |

### A.3 Full calibration and selective-prediction table

**Table A3. Calibration and selective-prediction metrics for all fourteen models.** Metrics are computed on pooled held-out predictions (N = 3,236). ECE/MCE use 15 equal-width bins; coverage at 95%/90% is the largest prefix whose cumulative accuracy meets that target. The seven focus models in Table 6 are a subset of this table.

| Model | Pooled acc. (%) | Top-2 (%) | Brier | ECE | MCE | AURC | Cov@95% | Cov@90% |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `msstat_convnext` | 85.82 | 92.34 | 0.2292 | 0.0674 | 0.1595 | 0.0605 | 54.9 | 90.0 |
| `dca_convnext` | 85.60 | 92.09 | 0.2331 | 0.0418 | 0.8038 | 0.0714 | 5.7 | 89.5 |
| `gabor_convnext` | 85.44 | 92.06 | 0.2330 | 0.0491 | 0.2261 | 0.0614 | 51.1 | 89.2 |
| `convnext_nano` | 85.29 | 92.52 | 0.2356 | 0.0604 | 0.2637 | 0.0628 | 51.5 | 88.4 |
| `sym_convnext` | 85.11 | 92.99 | 0.2351 | 0.0210 | 0.2551 | 0.0571 | 58.3 | 87.4 |
| `taxo_convnext` | 85.01 | 92.00 | 0.2446 | 0.0702 | 0.3162 | 0.0678 | 8.0 | 87.2 |
| `convnext_tiny` | 84.09 | 92.68 | 0.2432 | 0.0609 | 0.3123 | 0.0654 | 41.4 | 86.5 |
| `kolam_hybrid` | 83.90 | 91.63 | 0.2502 | 0.0464 | 0.8139 | 0.0636 | 46.6 | 85.1 |
| `convnext_tiny_224` | 83.03 | 91.56 | 0.2603 | 0.0531 | 0.1830 | 0.0739 | 5.3 | 84.2 |
| `vit_small` | 80.28 | 90.02 | 0.2972 | 0.0482 | 0.1509 | 0.0702 | 50.8 | 73.3 |
| `efficientnet_b4` | 77.19 | 88.13 | 0.3519 | 0.1324 | 0.2098 | 0.0796 | 48.5 | 68.9 |
| `dcam_net` | 76.76 | 87.14 | 0.3414 | 0.0526 | 0.1893 | 0.0899 | 35.4 | 67.7 |
| `efficientnet_b0` | 64.68 | 78.21 | 0.4763 | 0.0244 | 0.0718 | 0.1594 | 18.9 | 39.3 |
| `multiscale_dcca` | 27.22 | 42.52 | 0.8278 | 0.0237 | 0.1416 | 0.5674 | 0.3 | 4.0 |

### A.4 Reproducibility artifacts

The accompanying `figures/` and `tables/` directories contain the rendered figures and machine-readable supporting tables. The auditable image lists are `tables/gradcam_chosen_images.csv` and `tables/misclass_gallery_msstat.csv`; per-class recalls are in `tables/per_class_recall_ci.csv`; confusion pairs in `tables/confusion_pairs.md`; pooled summaries, selective-prediction results, and seed-stability points in `tables/pooled_summary.csv`, `tables/selective_prediction.csv`, and `tables/seed_stability_points.csv`. The benchmark manifest records the dataset fingerprint, duplicate-group SHA-256, split method, fold test sizes, and fold held-out index hashes. All numbers in the tables and figures were regenerated from the saved per-fold predictions.
