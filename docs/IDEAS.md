# Ideas backlog (distilled from months of discussion, Dec 2026)

Status: **adopted** (in the roadmap) · **deferred** (good, not now) · **rejected** (don't revisit without new evidence).
Add new ideas here instead of building them.

## Data & labelling
| Idea | Status | Note |
|---|---|---|
| Multi-hot L1–L7 schema (structure, motif, symmetry, medium, colour, occasion, region) | adopted | Replaces the single-label 12 classes, which mix objects and structures (Reviewer 3). KolamNetV2's 13 classes have the same flaw |
| VLM draft labels + description in a typed schema → human correction in Label Studio | adopted | `CURATION.md` C5. Descriptions can hallucinate, so experts check a sample |
| Label Studio ML backend with active-learning retraining | deferred | Importing pre-annotations is enough for now |
| Auto L3 symmetry / L5 colour from pixels | adopted | Validate against the gold set first |
| Escape hatch per level ("other" + note, confidence, needs-2nd-opinion) | adopted | Cluster the "other" notes every ~100 images; new labels come from those |
| Recover provenance for the old 3,236 images by near-dup matching | adopted | Week 2. Fixes the P0 rights gap |
| Blind label audit (annotators don't see model predictions); report original vs cleaned | adopted | Relabelling from consensus errors is circular |
| Request the KolamNetV2 dataset (2,608 images, 13 classes) from the authors | deferred | Low effort; send the email whenever convenient |
| Roboflow Universe sets (pragati/kolam, kolamdetector/kolam-project, vit-chennai/rangoli; CC BY 4.0) | deferred | Labels are poor, but the images are useful. Needs a collector and key check |
| Instagram via the Meta Content Library (college-sponsored application) | deferred | The only legitimate Instagram route |
| YouTube tutorial frames (official API) | deferred | Good for in-progress and step data later |
| External test set from new photographers (incl. the user's ~100 photos) | adopted for P2 | Freeze it and evaluate once. Never tune on it |
| Synthetic Kolam generator (Siromoney/Krithivasan dot-lattice grammars, exact labels) | deferred | The strongest "A*" angle (a structured benchmark of symmetry/loop/lattice understanding). Months of work |

## Models & analysis
| Idea | Status | Note |
|---|---|---|
| Frozen-feature probes (ConvNeXt-IN, DINOv2, CLIP, SigLIP) per level before training | adopted | Cheap model selection; also the evidence for or against SSL |
| SSL / DINO continued pretraining on the unlabelled corpus | deferred | Only if probes show headroom and the pool is ≥10k relevant images |
| Experimental ladder: scratch → ImageNet → generic SSL → domain SSL | deferred | Use it if SSL comes back. Fixed folds and an equal budget across rungs |
| Multi-task heads (sigmoid/BCE per level, per-class thresholds, mAP metric) | adopted for P2 | |
| GNN on the dot graph (dots = nodes, strokes = edges; GAT for explanations) | deferred | Needs dot and stroke extraction; P3+ |
| Eulerian / Hierholzer step decomposition → drawing tutorials | deferred | App phase |
| Stroke-sequence prediction (SketchRNN / transformer; synthetic pretraining) | deferred | App phase |
| ControlNet renderer | rejected for now | Fragile; 400–800 pairs |
| Grad-CAM per head as the explanation story | deferred | P2 uses label-grounded text; saliency is qualitative only |
| Explanation = text generated from the predicted labels (L1–L7) + retrieval of similar images | adopted for P2 | Must be faithful to the predicted labels; evaluate with a human rating sample |

## P0 revision (only if reviewers ask / before resubmission)
| Item | Note |
|---|---|
| Fixed-fold seed rerun | Current seeds change the folds and the initialisation together, so it can't be called "seed stability". Either rerun or rename it "run-to-run variability" |
| Fit temperature and selective-prediction thresholds on the inner validation set | The current coverage@95% numbers are oracle numbers |
| Append-only run manifest + git hash; commit the cluster-analysis script | Engineering only |
| Drop `dcam_net` / `multiscale_dcca` | A portability test under an unsuitable recipe invites a defensive review |
| Per-fold t-SNE (not concatenated across fold models) | |
| Small blind label audit (240–300 images, 2–3 raters, kappa/alpha) | |
| Holm, ECE/Brier, top-2, supergroup analysis | done in P0 |
| Data & rights statement: release IDs, hashes and splits; no raw images unless rights are clear | Provenance recovery feeds this |
| Fix reference: KolamNet = ACM ICVGIP 2022, DOI 10.1145/3571600.3571638 | Verify. The FestivalNet citation is also unverified |
| Reframe ideas: "Ties at the Top: a reliability audit…", "Reading a Kolam Image…" (`paper/rewrite_proposal.md`) | |

## Venues (verify fees, indexing and scope the week you submit)
- **P0 resubmission:**
  - Signal, Image and Video Processing
  - Pattern Analysis and Applications
  - Image and Vision Computing
  - JOCCH (best fit if there's a heritage co-author and a label audit)
  - Heritage Science / npj Heritage Science (APC ~$2.2k)
  - **Avoid MTAP**
- **P1 (data):** Data in Brief (fast), Scientific Data, npj Heritage Science, JOCCH.

## Rejected sources
- Pinterest, Google Images, Instagram scraping, Facebook, personal artist pages: against their terms, and there's no usable licence.
- Pexels and Unsplash: their terms forbid building ML datasets.
- Pixabay: has its own licence, not CC0, so check it before use.
- Dreamstime and Freepik: paid and anti-bot.
- Rights-reserved kolam sites: ikolam, rangolidesigns, vinnskolam, rangoliworld, telugusampada.

## Harness tools considered
- Karpathy guidelines: condensed into `CLAUDE.md`.
- Matt Pocock skills: only `handoff` was useful, so we have our own `/handoff`.
- Graphify: overkill at this repo size; the map in `CLAUDE.md` covers it.
