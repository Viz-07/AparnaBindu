# Paper asset guide — Kolam benchmark

Companion guide to `paper/manuscript.md` (source) and `paper/manuscript.pdf` (28-page compiled draft).
All numbers were computed from the curated bundle in `_results_local/kolam_analysis` (70/70 fold
prediction files) plus the raw dataset and saved weights. Canonical mined outputs are in
`_results_local/paper_outputs/{figures,tables}`; the versions cited by the manuscript are in
`paper/figures/` and `paper/tables/`.

## 1. Figures (`paper/figures/`)

All 13 figures embedded in the manuscript are listed below, plus the two standalone t-SNE panels.

| File | Content | Caption notes |
|---|---|---|
| `fig_dataset_examples.png` | 12 class exemplars with support and supergroup | One unmodified image per class, drawn from the full collection for orientation only; evaluation uses the held-out folds. |
| `fig_pareto_cost_accuracy.png` | two-panel accuracy--cost map: (A) all 14 models with low-accuracy baselines and Pareto step, (B) 14--30 M / 75--87% zoom with leader-line labels for all upper-cluster models | `convnext_nano` defines the low-cost frontier (14.96 M, 85.30%); `msstat_convnext` is highest accuracy (28.12 M, 85.81%); `multiscale_dcca` remains visible in Panel A. |
| `fig_supergroup_triage.png` | two-panel annotated heatmap for five representative models: (a) acceptance rate and (b) reliability of accepted images per supergroup | Separate colour scales and colorbars: acceptance is percentage of each supergroup accepted at the model's global 95% threshold; reliability is percentage of accepted images correct (diverging scale centred on 95%; red below, blue above). Every cell is numbered. |
| `fig_seed_stability.png` | seed lines 42/7/21 for anchor, `dca_convnext`, `msstat_convnext` | Per-fold mean values over five folds; dotted lines are three-seed means; ordering reverses across seeds; `dca_convnext` has the smallest spread (accuracy sd 0.41 pp). |
| `fig_per_class_recall.png` | per-class recall ± 95% Wilson CI, seven focus models | Classes ordered by mean recall across the seven models (hardest at left). Om and kambi are hardest on average; cow and loops easiest. |
| `fig_delta_recall_msstat_vs_tiny.png` | Δ per-class recall, M2 − anchor | Gains: butterfly +7.7, flower +7.6, om +5.7, elephant +4.4 pp; losses ≤ 2.1 pp (geometric, kambi, fish). |
| `fig_confusion_pooled.png` | row-normalised pooled confusion, anchor vs M2 | Shared floral–geometric–kambi confusion structure; M2's largest flow is geometric→flower (35 images, 7.6% of its errors). |
| `fig_cross_supergroup_errors.png` | % of errors crossing a supergroup boundary, all 14 models | Range 66.1–75.1% across all 14; 71.8–75.1% among strong models — the taxonomy does not structure residual errors. |
| `fig_tsne_compare.png` | side-by-side t-SNE (anchor left, M2 right) | Pooled held-out features, perplexity 30, PCA init, seed 0. Class-pure local clusters coexist with mixed neighbourhoods among floral, geometric, kambi, and butterfly points; qualitative only. |
| `fig_tsne_convnext_tiny.png`, `fig_tsne_msstat_convnext.png` | standalone t-SNE panels | Pre-combination panels; the manuscript uses `fig_tsne_compare.png`. |
| `fig_calibration.png` | reliability curves + ECE/Brier bars for seven focus models | 15 equal-width bins. `sym_convnext` best ECE (0.0210); `msstat_convnext` best Brier (0.2292) but ECE 0.0674; `dca_convnext`/`kolam_hybrid` low ECE with MCE > 0.80. |
| `fig_risk_coverage.png` | risk–coverage curves, max-softmax confidence | Dotted line = 5% error (95% accuracy). `sym_convnext` best AURC (0.0571) and cov@95 (58.3%); M2 best cov@90 (90.0%); `dca_convnext` only 5.7% at 95%. |
| `fig_gradcam_fold1.png` | same-image Grad-CAM, fold-1 group: anchor, M2, hybrid | Columns (left to right): butterfly, flower (`flower/kolam_0354.jpg`), geometric, kambi, om. All three models misclassify the flower as kambi (0.954–0.985); the other four are correct. These are qualitative localisations, not faithfulness measurements. |
| `fig_gradcam_fold4.png` | same-image Grad-CAM, fold-4 group: M1, M4, M5, M3, Nano | Columns: butterfly, geometric, kambi, om, peacock (`kolam_0117 (3).jpg`). On the peacock error, `sym_convnext`/`taxo_convnext` predict flower at 0.38/0.45 while `dca_convnext`/`gabor_convnext`/`convnext_nano` predict kambi at 0.98/0.97/0.61. Four other images correct. |
| `fig_misclass_gallery.png` | top eight confident M2 errors, deduplicated by duplicate cluster | Confidences 0.960–0.985; errors span flower, loops, geometric, and butterfly confused mainly with kambi, butterfly, flower, and loops. Exact list in `tables/misclass_gallery_msstat.csv`. |

## 2. Tables (`paper/tables/`)

- `pooled_summary.csv` — per-model pooled accuracy/F1, mean confidence, cross-supergroup error %.
- `selective_prediction.csv` — AURC and coverage at 95%/90% accuracy targets (seven focus models).
- `per_class_recall_ci.csv` — per-class recall with Wilson 95% CIs for all 14 models.
- `delta_recall_msstat_vs_tiny.csv` — per-class Δ recall (M2 − anchor).
- `confusion_pairs.md` — top confusion pairs for the seven focus models.
- `calibration_recomputed.csv` — Brier, ECE, MCE, top-2, reliability-bin data.
- `seed_stability_points.csv` — seed 42/7/21 per-fold means for the three rerun models.
- `gradcam_chosen_images.csv` — exact images, predictions, and confidences behind Figures 11–12.
- `misclass_gallery_msstat.csv` — exact images behind Figure 13 (clusters 1528, 2597, 2591, 2010, 1470, 67, 1538, 2034).

## 3. Headline numbers (verified)

**Focus models (seven):** `convnext_tiny` (anchor), `msstat_convnext` (M2), `dca_convnext` (M5),
`gabor_convnext` (M3), `convnext_nano`, `sym_convnext` (M1), `kolam_hybrid`.

**Seed 42 benchmark (per-fold mean ± sd, five folds; pooled 85.82/84.31 for M2):**
`msstat_convnext` 85.81 ± 1.91 acc / 84.30 ± 2.11 macro-F1; `dca_convnext` 85.59 ± 1.26 / 83.65 ± 1.79;
`gabor_convnext` 85.43 ± 1.11 / 83.56 ± 1.22; `convnext_nano` 85.30 ± 1.13 / 83.23 ± 1.59;
`sym_convnext` 85.10 ± 0.22 / 83.49 ± 0.79; `taxo_convnext` 85.01 ± 1.44 / 82.99 ± 1.78;
`convnext_tiny` 84.09 ± 1.86 / 82.28 ± 1.55; `kolam_hybrid` 83.90 ± 1.83 / 81.99 ± 1.67;
`convnext_tiny_224` 83.02 ± 2.25 / 80.37 ± 2.34; `vit_small` 80.28 ± 1.37 / 77.05 ± 1.33;
`efficientnet_b4` 77.18 ± 1.64 / 73.58 ± 1.69; `dcam_net` 76.74 ± 2.67 / 73.21 ± 2.98;
`efficientnet_b0` 64.69 ± 1.19 / 59.72 ± 1.92; `multiscale_dcca` 27.24 ± 3.29 / 20.88 ± 3.24.

**Paired tests vs anchor (pooled macro-F1 Δ [95% CI], Holm p):** M2 +2.00 [+0.79, +3.28], 0.0125
better; M5 +1.42 [+0.19, +2.67], 0.0448 better; M3 +1.34 [+0.05, +2.62], 0.0757 n.s.;
M1 +1.29 [−0.02, +2.67], 0.332 n.s.; `convnext_nano` +0.90 [−0.46, +2.23], 0.203 n.s.
All five other top-tier models are not reliably distinguishable from M2 (all Holm p ≥ 0.784).
`convnext_tiny_224` has a CI excluding zero (−1.92 [−3.40, −0.50]) but Holm p = 0.332, so it is
reported as no reliable difference under the pre-specified two-criterion rule.

**Seeds 42/7/21 (per-fold means):**
- `msstat_convnext`: acc 85.81 / 86.37 / 83.52; F1 84.30 / 84.99 / 81.83; 3-seed 85.23 ± 1.51 acc, 83.71 ± 1.66 F1.
- `dca_convnext`: acc 85.59 / 85.51 / 86.25; F1 83.65 / 83.56 / 84.15; 3-seed 85.78 ± 0.41 acc, 83.79 ± 0.32 F1 (most stable).
- `convnext_tiny`: acc 84.09 / 86.36 / 84.91; F1 82.28 / 84.76 / 83.59; 3-seed 85.12 ± 1.15 acc, 83.54 ± 1.24 F1.

**Selective prediction / calibration (focus seven, pooled N = 3,236):** `sym_convnext` best ECE 0.0210,
best AURC 0.0571, cov@95 58.3% (1,886 images), top-2 92.99%; `msstat_convnext` best Brier 0.2292,
best cov@90 90.0%, MCE 0.1595, but ECE 0.0674; `dca_convnext` ECE 0.0418 yet MCE 0.8038 and cov@95
only 5.7% (185 images); `kolam_hybrid` MCE 0.8139. Accuracy does not determine selective quality.

**Per-class recall (pooled):** Means across the seven focus models: om 69.0% (range 59.0–75.2),
kambi 69.2% (62.8–74.5), geometric 77.7% (73.8–84.5), flower 78.7% (71.9–83.4), butterfly 78.7%
(74.0–86.5), fish 80.6% (77.4–85.6); easiest cow 95.0%, loops 94.0%, peacock 90.5%, creeper 89.1%.
Kambi is lowest-recall for five of seven focus models; anchor and `kolam_hybrid` are lowest on om.
Across all 13 non-collapsed models, max om recall is 75.2% (M2) and max kambi recall is 74.5%
(anchor). `gabor_convnext` has the best loops recall (95.1%).

**Error structure:** 66.1–75.1% of errors cross a supergroup across all 14 models (71.8–75.1% among
strong models). Top flows: anchor flower→kambi (45 images, 8.7%), flower→geometric (42, 8.2%),
geometric→flower (31, 6.0%); M2 geometric→flower (35, 7.6%), flower→geometric (26, 5.7%),
flower→kambi (24, 5.2%), footprint→creeper (19, 4.1%). geometric→flower is the largest flow for
M5, M3, Nano, and M1; flower→geometric is largest for the hybrid. Footprint→creeper occurs in all
seven focus models (14–21 images each).

**M2 vs anchor recall changes:** +7.7 butterfly, +7.6 flower, +5.7 om, +4.4 elephant, +1.3 loops,
+0.6 peacock; −2.1 geometric, −2.1 kambi, −1.4 fish, −0.7 footprint, −0.6 creeper, −0.3 cow.

**Re-implementations under the shared recipe (not measurements of the original published models):**
`dcam_net` 76.74 ± 2.67% acc, −9.08 pooled macro-F1 points vs anchor, 25.93 ms latency;
`multiscale_dcca` 27.24 ± 3.29% acc, −60.86 macro-F1 points; emits all 12 labels but is skewed to
kambi 18.8%, creeper 17.0%, peacock 12.8%, loops 11.4% of predictions; fish 0.7%; recalls fish 0.0,
elephant 2.0, flower 5.3, butterfly 9.6%. The collapse is an observation about porting an
underspecified from-scratch architecture into a common recipe, not a claim about the published model.

## 4. Framing and claims to preserve

- Contributions are (1) a controlled 14-model comparison with paired and cluster-robust sensitivity,
  (2) evidence that the seed-42 top tier is a statistical tie and seed ordering is unstable,
  (3) a multi-axis operating-point map, and (4) an error/explainability analysis connecting
  statistics to failure modes.
- The 3,236-image dataset, duplicate-aware split, and metric suite are evaluation infrastructure,
  not headline contributions; metrics are established tools, not "new".
- Do not claim a new dataset, new metric, new methodology, new state of the art, or first Kolam
  dataset. Do not place published SOTA numbers (KolamNetV2 / FestivalNet) in results tables or make
  direct numerical comparisons to them; they use different data, class counts, and splits.
- Re-implementations are labelled `dcam_net` and `multiscale_dcca`, never as the published models.
- Showcase model remains `msstat_convnext` (best seed-42 point estimate), with the explicit caveat
  that it is not reliably distinguishable from five other top-tier models and ranks vary by seed.
- Grad-CAM/t-SNE are qualitative; no faithfulness metric was computed; branch-based models' last
  stage CAM reflects only the backbone contribution.

## 5. Limitations to state (already in Section 6)

- One scraped 12-class dataset; no external test set; residual label ambiguity / multi-motif images.
- Only three models rerun across seeds; the other 11 are single-seed at seed 42.
- Image-level tests assume independence; cluster-robust bootstrap/permutation is a sensitivity
  analysis (117 multi-image clusters; 244 images, 7.5%), not a separate dataset.
- One T4, single-image forward-pass latency only; input resolution is part of each model's
  operating point.
- Out-of-the-box calibration with 15 bins and max-softmax confidence; no temperature scaling,
  conformal prediction, or ensembles.
- Qualitative explainability only (no deletion/insertion faithfulness); re-implementations use the
  shared recipe, not original schedules/inputs.

## 6. Build and remaining human-only tasks

Build the PDF from the Markdown source (Windows, MiKTeX in PATH):

```powershell
.\.venv\Scripts\python.exe analysis\build_manuscript_tex.py
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

The converter writes ASCII-only LaTeX; the current PDF is 28 pages and compiles without errors
or overfull boxes. Re-run `analysis/refine_paper_figs.py` if regenerating the seed/per-class PNGs;
the same plotting logic is mirrored in `analysis/paper_mining.py`.

Only the authors can complete the remaining placeholders and submission steps:
1. Author names, affiliations, corresponding-author e-mail, and CRediT contributions.
2. Funding statement, competing-interests confirmation, and the target journal's generative-AI
   use statement.
3. Archive the dataset/code/manifests/checkpoints (e.g. Zenodo/institutional repository), insert
   the public URL and DOI in the Data and code availability statement, and confirm image source
   attribution and licences for redistribution.
4. Journal-specific formatting, cover letter, suggested reviewers (if required), and submission.
