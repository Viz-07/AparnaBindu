# Kolam Heritage-Art Classification — Benchmark, Analysis, and Paper Repository

> **Project status (Dec 2026):** this README describes **Paper 0** (the 14-model benchmark, submitted to J. Cultural Heritage, now frozen).
> The project has moved on to a provenance-first corpus and multi-label (L1–L7) work. Start with [`CLAUDE.md`](CLAUDE.md) and
> [`docs/STATUS.md`](docs/STATUS.md); the plan is in [`docs/ROADMAP.md`](docs/ROADMAP.md) and the new collector is in
> [`heritage_corpus_collector/`](heritage_corpus_collector/).


**Repository:** https://github.com/Viz-07/AparnaBindu  
**Status:** Research/model repository only. This is not a deployment project, web app, API service, or production pipeline; do not add deployment workflows, hosting configs, or production/preview targets here.

---

## 1. What this project is actually trying to do

This repository supports an **empirical vision-model paper**, not a claim of a new Kolam classifier, a new dataset, a new metric, or a state-of-the-art model.

The specific use case is fine-grained cultural-heritage image classification on a 12-class, 3,236-image Kolam collection. The broader research question is:

> What does it mean to optimise, evaluate, and understand modern vision models when a domain is small, visually ambiguous, and heritage-focused — where accuracy alone cannot tell you which model is actually useful?

The paper (draft title: *“One Benchmark, Many Operating Points: A Duplicate-Aware 14-Model Evaluation with Calibration, Selective Prediction, and Cross-Model Explainability for Kolam Heritage-Art Classification”*) uses Kolam as a concrete test case to study how architectures differ in:

- accuracy and macro-F1 under one shared training protocol;
- stability across folds and random seeds;
- parameter count and inference latency;
- calibration (Brier, ECE, MCE);
- selective prediction / human-review triage (AURC and coverage at 95% and 90% accuracy);
- per-class strengths and persistent confusion patterns;
- qualitative explainability (same-image Grad-CAM and t-SNE);
- what happens when published architectures are re-implemented from descriptions into a shared recipe.

The dataset, duplicate-aware split, and metric suite are **evaluation infrastructure**, not headline contributions. Established statistical and evaluation tools (paired bootstrap, McNemar, Holm correction, calibration metrics, selective prediction) are applied consistently; they are not presented as newly invented methods.

### The four intended contributions

1. **Controlled comparative evaluation with statistical and cluster-robust sensitivity.** Fourteen models trained with the same optimizer, schedule, augmentation policy, inner-validation early stopping, and duplicate-aware outer folds.
2. **Evidence that the seed-42 top tier is a statistical tie and seed ordering is unstable.** Small single-seed gains should not drive architecture selection in this regime.
3. **A multi-axis operating-point map.** Different models win on different axes/use cases:
   - `msstat_convnext` (M2): seed-42 point-estimate leader and best Brier; showcase model, but not reliably separated from five other top-tier models;
   - `sym_convnext` (M1): best calibration, best AURC, highest coverage at 95% accuracy for review triage;
   - `convnext_nano`: cost–accuracy frontier (smallest/fastest competitive model);
   - `dca_convnext` (M5): most seed-stable across the three-seed rerun, but severely overconfident when used with raw max-softmax confidence;
   - `gabor_convnext` (M3): close alternative with a fixed line-structure prior.
4. **Error and explainability analysis linking statistics to failure modes.** Residual errors concentrate in fine-grained floral/geometric/kambi/butterfly/loops confusions; most strong-model errors cross human-defined supergroups; Grad-CAM shows broadly similar motif localisation across architectures; confident errors reveal plausible label ambiguity or multi-motif cases.

### Framing rules collaborators must preserve

- Do **not** claim a “new dataset”, “new metric”, “new methodology”, “new state of the art”, or “first Kolam dataset”.
- Do **not** put published KolamNetV2 / FestivalNet accuracy numbers into our results tables or make direct numerical comparisons: their datasets, class counts, and splits differ.
- Name the two re-implementations `dcam_net` and `multiscale_dcca`; label them as re-implementations from published descriptions under our shared recipe, **not** as the published models or official code.
- Keep `msstat_convnext` as the showcase model by seed-42 point estimate, with the explicit caveat that it is statistically indistinguishable from other top-tier models and rankings change across seeds.
- Present the dataset/split/metrics as evaluation infrastructure, not as headline novelty.
- Treat Grad-CAM and t-SNE as qualitative evidence only; no deletion/insertion faithfulness metric was computed.
- Do not add deployment/app/API scaffolding to this repository unless the project scope explicitly changes.

---

## 2. Repository tree — what to open for which question

```text
.
├── README.md                          ← you are here: project purpose, map, rules
├── CLAUDE.md / docs/                  ← agent guide, status, roadmap, curation plan, ideas, decisions
├── heritage_corpus_collector/         ← NEW provenance-first corpus collector (active work)
├── .gitattributes                     ← Git LFS rules (`*.pth` checkpoints stored via LFS)
├── .gitignore                         ← ignores .env, .venv, _archive, *.log, caches
│
├── kolam_folders/                     ← THE DATASET: 3,236 labelled Kolam images in 12 class folders
│   ├── butterfly/ (104)               └── animal supergroup starts here
│   ├── cow/ (288)
│   ├── elephant/ (252)
│   ├── fish/ (146)
│   ├── peacock/ (311)
│   ├── creeper/ (347)                 └── floral supergroup
│   ├── flower/ (512)
│   ├── footprint/ (287)               └── symbol supergroup
│   ├── om/ (105)
│   ├── geometric/ (290)               └── geometric supergroup
│   ├── kambi/ (145)
│   └── loops/ (449)
│
├── kolam_pipeline/                    ← CANONICAL reproducible benchmark code
│   ├── run_all.py                     ← entry-point helpers (do not use “run all” blindly; Step 7 multi-seed auto-starts training)
│   ├── data/
│   │   ├── kolam_dataset.py           ← dataset indexing, class/supergroup definitions, transforms
│   │   └── kolam_splits.py            ← StratifiedGroupKFold 5-fold split logic
│   ├── duplicates/
│   │   ├── duplicate_audit.py         ← thumbnail/FLIP duplicate clustering (cosine ≥ 0.98, strict 0.995; final 117 multi-image clusters / 244 images)
│   │   └── check_duplicates.py        ← duplicate check utility
│   ├── models/
│   │   ├── __init__.py                ← model registry / roster wiring
│   │   ├── custom_models.py           ← in-house M1–M5 variants + `dcam_net`, `multiscale_dcca` re-implementations
│   │   ├── kolam_hybrid_model.py      ← `kolam_hybrid` (ConvNeXt + small ViT head)
│   │   └── smoke_test.py              ← quick model construction checks
│   └── benchmark/
│       ├── kfold_benchmark.py         ← 5-fold training/evaluation, per-fold + mid-fold checkpoint/resume, AMP, early stopping
│       ├── diagnostics.py             ← calibration, selective prediction, per-class, confusion, error structure
│       ├── compare_models.py          ← paired bootstrap CIs, McNemar + Holm, cluster-robust sensitivity
│       └── seed_summary.py            ← multi-seed summaries (seeds 42 / 7 / 21)
│
├── analysis/                          ← PAPER-SPECIFIC mining, figures, and manuscript build
│   ├── paper_mining.py                ← canonical generation of paper figures/tables from saved predictions
│   ├── refine_paper_figs.py           ← refined seed-stability and per-class-recall figures
│   ├── gradcam_fig.py                 ← same-image cross-model Grad-CAM figures
│   └── build_manuscript_tex.py        ← Markdown → ASCII LaTeX converter (tables, floats, Unicode escaping)
│
├── paper/                             ← PAPER DELIVERABLES
│   ├── README.md                      ← build steps + author-only checklist
│   ├── asset_guide.md                 ← figure/table guide, verified headline numbers, framing rules, submission checklist
│   ├── manuscript.md                  ← SOURCE OF TRUTH for the paper text/captions
│   ├── manuscript.tex                 ← generated LaTeX (do not edit by hand)
│   ├── manuscript.pdf                 ← compiled 28-page draft
│   ├── figures/                       ← 13 embedded figures + 2 standalone t-SNE panels
│   └── tables/                        ← supporting CSVs and auditable image lists
│
├── _results_local/                    ← COMPLETE BENCHMARK OUTPUTS (committed; LFS for checkpoints)
│   ├── kolam_analysis/                ← main seed-42 analysis bundle
│   │   ├── models/<14 model names>/    ← per-fold saved predictions/data (`fold_*_data.npz`)
│   │   ├── reports/                    ← best place to verify numbers:
│   │   │   ├── benchmark_table.md/.csv
│   │   │   ├── model_comparison*.md/.csv     ← paired tests vs anchor and all models
│   │   │   ├── cluster_robust.md              ← cluster-robust sensitivity
│   │   │   ├── diagnostics.md / diagnostics_metrics.csv / diagnostics_per_class.csv / diagnostics_supergroup.csv
│   │   │   ├── seed_summary.md/.csv
│   │   │   ├── duplicate_clusters.csv / duplicate_label_conflicts.csv / duplicate_groups.pre_audit.json
│   │   ├── figures/                    ← confusion matrices, ROC-AUC, learning curves
│   │   ├── benchmark_summary.json / benchmark_checkpoint.json / run_manifest.json
│   ├── kolam_results_final/           ← seed-42 5-fold outputs for all 14 models
│   ├── kolam_results_final_seed7/     ← seed-7 rerun for `convnext_tiny`, `dca_convnext`, `msstat_convnext`
│   ├── kolam_results_final_seed21/    ← seed-21 rerun for the same three models
│   ├── weights/                       ← 8 saved fold checkpoints (Git LFS)
│   └── paper_outputs/                 ← canonical mined outputs & PDF build artifacts
│       ├── figures/  tables/
│       └── pdf_preview/               ← rendered page PNGs for layout review
│
└── (local-only, not in Git)
    ├── .env                           ← optional HF_TOKEN; never upload
    ├── .venv/                         ← local virtual environment
    └── ../kolam_archive/              ← superseded material moved out of the repo (2026-12-25 cleanup)
```

### Fast lookup guide

| Need to know… | Open this |
|---|---|
| What the paper argues / exact wording | `paper/manuscript.md` |
| Final formatted draft | `paper/manuscript.pdf` |
| Verified headline numbers, figure/table captions, claims to preserve | `paper/asset_guide.md` |
| Overall benchmark table | `_results_local/kolam_analysis/reports/benchmark_table.md` |
| Paired tests vs anchor / vs showcase model | `_results_local/kolam_analysis/reports/model_comparison.md`, `model_comparison_vs_tiny.md`, `cluster_robust.md` |
| Calibration / selective prediction / per-class diagnostics | `_results_local/kolam_analysis/reports/diagnostics.md` + `paper/tables/calibration_recomputed.csv`, `selective_prediction.csv`, `per_class_recall_ci.csv` |
| Seed variability | `_results_local/kolam_analysis/reports/seed_summary.md`, `paper/tables/seed_stability_points.csv`, `paper/figures/fig_seed_stability.png` |
| Duplicate audit and split logic | `kolam_pipeline/duplicates/duplicate_audit.py`, `kolam_pipeline/data/kolam_splits.py`, `_results_local/kolam_analysis/reports/duplicate_clusters.csv` |
| Exact model mechanisms / roster | `kolam_pipeline/models/custom_models.py`, `kolam_pipeline/models/kolam_hybrid_model.py`, `paper/manuscript.md` §3.3 + Table 2 |
| Exact training/evaluation protocol | `kolam_pipeline/benchmark/kfold_benchmark.py`, `paper/manuscript.md` §3.4–3.5, `run_manifest.json` |
| Exact Grad-CAM / error-gallery images | `paper/tables/gradcam_chosen_images.csv`, `paper/tables/misclass_gallery_msstat.csv` |
| Paired confusion pairs | `paper/tables/confusion_pairs.md` |
| Rebuild paper | `paper/README.md` + section 5 below |

---

## 3. What was given / what is in the benchmark

### Dataset

- **3,236 images**, **12 classes**:
  - animal supergroup: butterfly (104), cow (288), elephant (252), fish (146), peacock (311)
  - floral supergroup: creeper (347), flower (512)
  - symbol supergroup: footprint (287), om (105)
  - geometric supergroup: geometric (290), kambi (145), loops (449)
- Duplicate audit found **117 multi-image clusters** (107 pairs + 10 triples), **244 images (~7.5%)**, zero cross-class conflicts. Final grouping SHA-256 is recorded in the manifests. Duplicate groups stay inside folds; the 5-fold outer split uses `StratifiedGroupKFold` (seed 42), with test fold sizes `[637, 643, 658, 652, 646]`.
- Fold test sets are held out; 15% of training data is used as inner validation for early stopping.

### Fourteen-model roster

- **Baselines (6):** `convnext_tiny` (anchor, 380 px), `convnext_tiny_224` (resolution control), `convnext_nano`, `efficientnet_b0`, `efficientnet_b4`, `vit_small`.
- **Labelled re-implementations (2):** `dcam_net` (KolamNetV2-inspired EfficientNet-B4 + attention, 380 px), `multiscale_dcca` (FestivalNet-inspired from-scratch multi-scale attention, 224 px).
- **In-house variants on the ConvNeXt-Tiny anchor (5):**
  - M1 `sym_convnext`: Fourier-magnitude symmetry branch
  - M2 `msstat_convnext`: multi-scale mean/std pooled statistics branch (**showcase / seed-42 leader**)
  - M3 `gabor_convnext`: fixed multi-orientation/scale Gabor response branch
  - M4 `taxo_convnext`: hierarchical supergroup-to-class head
  - M5 `dca_convnext`: CBAM-style channel+spatial attention with zero-initialised residual gate
- **Hybrid (1):** `kolam_hybrid`: ConvNeXt-Tiny + small ViT token-attention head.

### Shared training protocol (seed 42 unless stated)

- 5 folds, up to 30 epochs, patience 6, min_delta 0.5, batch 32, AdamW (weight decay 0.05), LR 5e-5 body / 5× for heads, 1-epoch warmup + cosine decay, class-balanced cross-entropy with label smoothing 0.1, AMP, early stopping on inner-validation macro-F1.
- Inputs: longest side resize + pad; ImageNet normalisation. Class-specific augmentation (flips/rotations/color/noise/blur variants).
- Hardware/software recorded in the run manifests (Tesla T4; Python 3.13; torch 2.14.1+cu130; timm 1.0.31).

### Headline verified results

- Seed-42 point leader: `msstat_convnext` at **85.81 ± 1.91%** mean-fold accuracy and **84.30 ± 2.11%** macro-F1 (pooled 85.82 / 84.31). `dca_convnext`: 85.59 ± 1.26 / 83.65 ± 1.79. Anchor `convnext_tiny`: 84.09 ± 1.86 / 82.28 ± 1.55.
- Paired pooled macro-F1 vs anchor: `msstat_convnext` +2.00 points (95% CI +0.79 to +3.28; Holm p = 0.0125); `dca_convnext` +1.42 (+0.19 to +2.67; Holm p = 0.0448). The other five top-tier models are **not reliably distinguishable** from M2 (all Holm p ≥ 0.784).
- Three-seed reruns (42/7/21, per-fold mean): `msstat_convnext` 85.23 ± 1.51 (anchor 85.12 ± 1.15, `dca_convnext` 85.78 ± 0.41); seed ordering reverses.
- Operating points: `sym_convnext` best ECE (0.0210), AURC (0.0571), coverage@95% (58.3%); `msstat_convnext` best Brier (0.2292) and coverage@90% (90.0%); `dca_convnext` low ECE (0.0418) but MCE 0.8038 and coverage@95% only 5.7%; `convnext_nano` frontier at 85.30% with 14.96 M params / 9.54 ms.
- Hardest classes: `om` and `kambi` (mean recalls ≈ 69%); cross-supergroup errors are 66–75% of errors across all models (72–75% among strong models).
- Re-implementation warning: `dcam_net` 76.74%, `multiscale_dcca` 27.24% under the shared recipe — an illustration of porting underspecified published designs, not a measurement of the original published models.

> If any number here conflicts with the generated reports or `paper/asset_guide.md`, treat the reports/asset guide as authoritative and update the README.

---

## 4. Working on the paper (for collaborators and AI agents)

1. **Read first:** `paper/asset_guide.md` (framing rules + verified numbers + limitations) → `paper/manuscript.md` (source of truth).
2. **Never edit `paper/manuscript.tex` by hand.** Edit `paper/manuscript.md`, then regenerate LaTeX and PDF:

   ```powershell
   .\.venv\Scripts\python.exe analysis\build_manuscript_tex.py
   $env:PATH = "C:\Users\Dell\AppData\Local\Programs\MiKTeX\miktex\bin\x64;$env:PATH"
   Push-Location paper
   pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
   pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
   Pop-Location
   ```

3. **Regenerate supporting figures** only from saved predictions/results (not from memory):
   - `analysis/paper_mining.py` — canonical mined figures/tables → `_results_local/paper_outputs/`
   - `analysis/refine_paper_figs.py` — refined seed-stability and per-class-recall figures
   - `analysis/gradcam_fig.py` — Grad-CAM panels (requires model/checkpoints/data environment)
4. **Before changing claims:** verify against `_results_local/kolam_analysis/reports/` and `paper/tables/`. Keep uncertainty language (paired CIs/Holm p-values, seed variability) and re-implementation caveats.
5. **Do not** rerun training unnecessarily; checkpoints/resume are supported per fold and mid-fold for runtime/credit interruption. Avoid “Run all” because Step 7 can auto-start multi-seed training; run cells/jobs individually.
6. **Do not upload** `.env` / `HF_TOKEN` or `.venv`. `.pth` checkpoints use Git LFS.
7. **Repository scope:** this is the model/research artifact, not a deployment. Do not add production/preview deployment config, hosted apps, or CI deployment jobs.

### Author-only before journal submission

- Insert author names, affiliations, corresponding-author e-mail, CRediT roles.
- Add funding statement, competing-interests confirmation, and target journal’s generative-AI use statement.
- Archive code/manifests/predictions/checkpoints externally if the journal requires a DOI, and insert the URL/DOI in Data and code availability.
- Confirm image source attribution/licensing and journal-specific formatting, cover letter, and submission requirements.
