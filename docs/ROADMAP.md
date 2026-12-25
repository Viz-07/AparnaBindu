# Roadmap — 12-week paper push (start 2026-12-28, end ~2027-03-21)

After week 12 the time goes to reviewer revisions, not new scope. Ideas that don't fit go to `IDEAS.md`.

## Paper sequence
| # | Working title / claim | Status | Depends on |
|---|---|---|---|
| **P0** | "One Benchmark, Many Operating Points": 14-model duplicate-aware benchmark on the old 3,236-image, 12-class set | Submitted to J. Cultural Heritage (Word), mainly for reviews | — |
| **P1** | **Corpus and labelling paper**: a provenance-first, multi-label (L1–L7) Kolam-family corpus; a VLM-assisted annotation protocol with measured agreement; data analysis (composition, label co-occurrence, which levels are visually learnable from frozen features) | Weeks 1–6 | collection done |
| **P2** | **Multi-label classification + grounded explanation**: per-level classifiers chosen from P1's analysis; a description generated from the predicted labels; tests of whether the explanations are faithful | Weeks 7–12 | P1 labels |
| P3 (later) | System/app: retrieval for sketch, photo or text; tutorials; heritage site | after week 12 | P2 |

SSL / domain pretraining is **not** in the 12 weeks. It comes back only if P1's frozen-feature probes show clear headroom (see `IDEAS.md`).

## Weekly plan
| Wk | Goal | Done when |
|---|---|---|
| 1 | Finish collection; consolidate (reconcile → build_metadata → validate → term mining); cleanup and harness | `master_metadata.csv` final; counts per source and licence in STATUS |
| 2 | **C1 relevance filter + C2 near-dup clustering.** Link the old 3,236 images to the corpus (provenance recovery). Rights tiers | `relevance` and `cluster_id` columns; recovered-provenance count for P0 |
| 3 | **Schema v1 freeze** (term-mining review). Annotation guide. VLM draft-label prompt + Pydantic schema. Pilot 200 images with two annotators | schema committed; pilot kappa per level |
| 4 | Gold set of ~1,000 images (stratified by source and level), human-verified in Label Studio | gold JSON export; VLM accuracy per level |
| 5 | Auto-label the rest with confidence; **data mining**: frozen-feature probes (ConvNeXt-IN, DINOv2, CLIP, SigLIP) per level, UMAP, source shift | `reports/analysis/` tables and figures |
| 6 | Write and submit P1 (target: Data in Brief / Scientific Data / npj Heritage Science / JOCCH; decide in week 5) | submitted |
| 7–8 | P2 models: multi-label heads on the probe winners, source-aware splits, calibration. Reuse `kolam_pipeline` | per-level mAP with CIs |
| 9–10 | Explanation generator (labels → templated text + LLM polish) + evaluation (human rating sample, label-consistency check) | eval table |
| 11–12 | Write and submit P2 | submitted |

**Gates:**
- End of week 2: if relevant unique images < 10k, narrow the claims (or add Roboflow / NC datasets by request) before labelling.
- End of week 4: if VLM per-level accuracy is < 70% on a level, that level becomes human-only or is dropped from P1.

## P0 reviewer-response kit (only when reviews arrive)
Known weak points, already diagnosed (see `IDEAS.md` › P0 revision):
- The seed experiment changes the folds as well as the initialisation.
- Selective-prediction thresholds are chosen using test labels.
- The run manifest got overwritten.
- There's no label-agreement study.
- Image rights are undocumented. **P1 fixes this, because provenance recovery happens in week 2.**
