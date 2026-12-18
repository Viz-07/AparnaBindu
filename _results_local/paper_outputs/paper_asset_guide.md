# Paper asset guide — Kolam benchmark (results, figures, claims)

Everything below was computed locally from the curated bundle
(`_results_local/kolam_analysis`, 70/70 fold npz) plus the raw dataset and saved weights.
Outputs live in `_results_local/paper_outputs/{figures,tables}`.

## 1. Figures (suggested captions)

| File | Content | Suggested caption (short) |
|---|---|---|
| `fig_pareto_cost_accuracy.png` | params vs accuracy with Pareto frontier | Accuracy–cost frontier: ConvNeXt-Nano attains 85.3% at 15.0 M params / 9.5 ms, dominating the cost axis; the M-designs cluster at ~28 M with ≤ +1.7 pp over the anchor. |
| `fig_seed_stability.png` | acc & F1 across seeds 42/7/21 for anchor, M5, M2 | Leaderboard order is seed-dependent: `msstat_convnext` drops 2.9 pp at seed 21, `dca_convnext` is the most stable (σ 0.41 pp); the anchor's own swing (84.1→86.4) rivals most reported gaps. |
| `fig_risk_coverage.png` | risk–coverage curves (max-softmax) | Selective prediction: all models can auto-accept 40–58% of images at ≥95% accuracy; confidence quality, not accuracy, decides the review budget. |
| `fig_calibration.png` | reliability curves + ECE/Brier bars | Calibration diverges from accuracy: `sym_convnext` (ECE 0.021) is best calibrated; `dca_convnext` has low ECE but MCE 0.80 (bad tail bin); `msstat_convnext` wins Brier but not ECE. |
| `fig_per_class_recall.png` | per-class recall ±95% Wilson CI (7 focus models) | Hardest classes: kambi (0.61–0.72), om (0.59–0.75), geometric, butterfly; animal/symbol classes are largely solved. |
| `fig_delta_recall_msstat_vs_tiny.png` | Δ recall per class, M2 − anchor | M2's paired gain is concentrated in butterfly (+7.7 pp), flower (+7.6 pp), om (+5.7 pp), elephant (+4.4 pp) — multi-scale statistics help fine multi-component motifs. |
| `fig_confusion_pooled.png` | row-normalised pooled confusion, anchor vs M2 | Residual confusion is fine-grained (flower↔geometric↔kambi), not coarse-supergroup. |
| `fig_cross_supergroup_errors.png` | % of errors crossing a supergroup (all 14) | 66–75% of every model's errors cross a supergroup — the 4-group taxonomy does not structure the errors. |
| `fig_tsne_convnext_tiny.png` / `fig_tsne_msstat_convnext.png` | t-SNE of penultimate features | Class clusters are largely separated; kambi/flower/geometric show the overlapping fringes predicted by the confusion analysis. |
| `fig_gradcam_fold1.png` | same-image Grad-CAM: anchor, M2, hybrid (fold-1 held-out) | CAMs of all three models localise on motif strokes; M2's multi-scale pooling attends to texture scale rather than a single region; all three confidently mislabel one flower kolam as kambi (0.95–0.98) — a label-ambiguity exhibit, not a model defect. |
| `fig_gradcam_fold4.png` | same-image Grad-CAM: M1, M4, M5, M3, Nano (fold-4 held-out) | Attention maps are qualitatively similar across designs; differences appear in emphasis (Gabor/M1 on line structure) rather than localisation — consistent with the statistical tie. |
| `fig_misclass_gallery.png` | 8 confident held-out errors of M2 (cluster-deduped) | Confident errors are dominated by flower/geometric/kambi interchange; several show plausible label ambiguity. |

## 2. Tables

- `pooled_summary.csv` — per-model pooled accuracy/F1, mean confidence, cross-group error %.
- `selective_prediction.csv` — **review-budget table** (headline numbers below).
- `per_class_recall_ci.csv` — per-class recall with Wilson CIs (all 14 models).
- `delta_recall_msstat_vs_tiny.csv` — per-class Δ recall (M2 − anchor).
- `confusion_pairs.md` — top confusion pairs for the 7 focus models.
- `gradcam_chosen_images.csv` — exactly which images back the CAM figures (auditable).
- `seed_stability_points.csv`, `calibration_recomputed.csv`, `misclass_gallery_msstat.csv`.

## 3. Headline numbers (verified from pooled npz)

**Selective prediction / review budget** (max-softmax, N = 3,236):

| model | acc | AURC | cov@95% acc | cov@90% acc |
|---|---|---|---|---|
| sym_convnext | 85.11 | **0.0571** | **58.3%** (1,886 imgs) | 87.4% |
| msstat_convnext | 85.82 | 0.0605 | 54.9% (1,777) | **90.0%** |
| gabor_convnext | 85.44 | 0.0614 | 51.1% | 89.2% |
| convnext_nano | 85.29 | 0.0628 | 51.5% | 88.4% |
| convnext_tiny | 84.09 | 0.0654 | 41.4% (1,340) | 86.5% |
| dca_convnext | 85.60 | 0.0714 | 5.7% (185) | 89.5% |

Key insight: **accuracy ≠ selective quality.** `dca_convnext` is 1.5 pp above the anchor but
can only auto-accept 5.7% of images at 95% accuracy (overconfident, mean conf 0.86), while
`sym_convnext` — statistically tied on accuracy — auto-accepts 58.3%. The best
cataloguing workflow asset is M1 (calibration/stability), not the top-accuracy model.

**Seed instability:** convnext_tiny 84.09→86.36→84.91; msstat 85.81→86.37→83.52;
dca 85.59→85.51→86.25 (3-seed sd: 1.15 / 1.51 / 0.41 pp). Single-seed rankings in this
problem class are fragile — the paper's protocol (paired + multi-seed) is the contribution.

**Where M2 wins (Δ recall vs anchor):** butterfly +7.7, flower +7.6, om +5.7,
elephant +4.4 pp; it loses ≤2.1 pp on geometric/kambi/fish. Gains concentrate on
multi-component fine motifs — consistent with the multi-scale mean/std design intent.

**Error structure:** 72–75% of errors cross a supergroup for all strong models;
top pairs are flower↔geometric, flower↔kambi, footprint→creeper. The hardest class
is kambi (best recall 0.72). The Grad-CAM flower→kambi case (all models ≥0.95 confident)
suggests residual label ambiguity in the scraped data — discuss in limitations.

**Reproducibility observation:** re-implementations under an identical recipe range from
−8.7 pp (dcam_net) to collapse (multiscale_dcca 27.2%, predicts kambi/loops/creeper only).
Frame as an observation about private-code evaluation, not an accusation.

## 4. Claimed contributions (honest, Q1-style)

1. **Benchmark + protocol**: 12-class, 3,236-image, duplicate-audited Kolam dataset with a
   nested 5-fold protocol whose every number is regenerable from manifests.
2. **Multi-seed paired evaluation methodology for heritage-CV leaderboards**, showing
   single-seed ordering instability (seed-swing up to 2.9 pp) and cluster-robust paired
   tests as the appropriate standard.
3. **Domain-informed design study (M1–M5)**: small inductive-bias additions buy +0.8–2.0
   macro-F1 over the anchor, but the top tier is a statistical tie whose ranking flips
   across seeds; each design has a distinct operating point (M2 accuracy/Brier, M1
   stability/selectivity, M3 line-structure, M5 attention, M4 taxonomy head).
4. **Accuracy–cost–calibration–selectivity trade-off map**, with ConvNeXt-Nano on the
   Pareto frontier (85.3% @ 15M/9.5 ms) and M1 as the best review-workflow model
   (58% auto-accept at 95% accuracy).
5. **Applied cataloguing workflow**: risk–coverage analysis turns benchmark numbers into
   an operating envelope for digitisation projects (auto-accept vs expert-review split).
6. **Qualitative explainability across designs** (Grad-CAM, same held-out images per group)
   showing that architectural differences change *emphasis*, not localisation.

## 5. Limitations to state

- 3.2k images, single dataset, scraped provenance; residual label ambiguity (exhibit: the
  flower→kambi Grad-CAM case; flower↔kambi is a top confusion pair for every model).
- Duplicate clusters (117) remain in the pooled evaluation; cluster-robust tests are the
  sensitivity analysis, not a different dataset.
- CAMs are qualitative; no faithfulness metric (deletion/insertion) was computed.
- One T4, one seed family for the 11 non-finalist models; 224/380 resolution confound for
  `efficientnet_b0`/`multiscale_dcca`.
- `multiscale_dcca` is a failed re-implementation (reported, not excused).

## 6. What remains (human tasks only)

1. Write the manuscript around these assets (results section ≈ Sections 3–5 above).
2. Decide the main-table roster (suggested: anchor, nano, 224-control, M1, M2, M3, M5,
   hybrid, EffNet-B4, ViT-S; appendix: M4, EffNet-B0, dcam_net, multiscale_dcca).
3. Optional: regenerate any figure at different DPI/format on request.
