# Dataset curation plan (after scraping)

Principle: **flag, don't delete.** Each stage adds columns to the image table (`master_metadata.csv`, or a joined `curation.parquet`) and writes one report. Filtering happens only when a training or release split is exported.

## C0 — Consolidate (scripts exist)
`retry_failures → reconcile_exact → build_metadata → validate_images → validate_metadata → term_mining`.
Output: final unique-image table, licence × source table, unmapped terms.

## C1 — Relevance (is it a kolam-family design at all?)
The scrape contains festivals, people, ponds, Theyyam, products, vectors and so on.
- Embed every image once with **one CLIP/SigLIP model** and **DINOv2**, cached to `data/embeddings/*.npy`. The embeddings are reused by C2, C5 and the analysis.
- Score: zero-shot prompts ("a kolam floor drawing", "rangoli", "people at a festival", "a pond", …) plus kNN similarity to positive exemplars (the old `kolam_folders/` 3,236) and to negatives sampled from the excluded and off-topic sources.
- Review the uncertain band with contact sheets (`reports/contact_sheets/`), roughly a few hundred images, and set the thresholds from that.
- Columns:
  - `relevance` ∈ {kolam, kolam_in_scene, off_topic}
  - `view_type` ∈ {design_closeup, in_situ_photo, competition/event, illustration_vector, product, synthetic, step_by_step}

## C2 — Near-duplicates and provenance recovery
- Candidates: cosine on DINOv2 plus phash Hamming distance. Calibrate thresholds by reviewing about 200 pairs across score bands. (Pilot lesson: phash alone merged 500 different line drawings.)
- Cluster the near-duplicates. Pick one representative per cluster: best licence first, then highest resolution, then real over synthetic. Merge every member's sightings into the representative.
- **Provenance recovery for P0:** match the 3,236 `kolam_folders/` images against the corpus. Every match gets a source URL and licence, which goes into the P0 response.
- Columns: `cluster_id`, `cluster_role` (rep/member), `p0_match` (old filename).
- Splits later group by `cluster_id` (and by uploader/source, to stop the same author leaking across splits).

## C3 — Quality flags
`min_side`, blur (variance of Laplacian), text/watermark presence (OCR box area), `is_synthetic`, aspect ratio. These are flags only; the cut-offs are decided per experiment.

## C4 — Rights tiers (decides what P1 can release)
| Tier | license_family | Release |
|---|---|---|
| A | cc0, pd, by, by-sa, gfdl, other-open | images can be redistributed |
| B | by-nc*, by-nd*, noc-nc | research use; release ID + URL + labels; ask authors for big sets |
| C | arr, unknown | analysis/training only after review; release URL + labels at most |

Report the tier × source × relevance counts. Top tier-B datasets are where to "convince the authors".

## C5 — Labelling (L1–L7, multi-hot; zero values per level allowed)
Levels:
- L1 structure (sikku/kambi, pulli, padi, freehand, neli, kambi-kodu, lotus radial)
- L2 motif (13+ classes)
- L3 symmetry
- L4 medium
- L5 colour
- L6 occasion
- L7 region

Before labelling, freeze schema v1 after reviewing `reports/unmapped_terms.csv`. Candidates already surfaced:
- flower carpet → L4
- mahabali → an Onam motif
- complexity / continuity → possibly a new level

**Do not trust the old `kolam_folders/` labels.** Files there are badly named, or still have default names, and the class labels are noisy. Use those images only as *relevance* exemplars ("this is a kolam"), never as label ground truth. They get relabelled under L1–L7 like everything else.

**Model split (free/local only):**
- **Surface levels** (L2 motif, L5 colour, L4 medium): SigLIP zero-shot (`google/siglip-so400m-patch14-384`, local).
  - Its sigmoid gives an independent score per label, which suits multi-hot.
  - Prompt with descriptive templates ("a floor rangoli made of white rice flour"), not bare words.
- **Cultural/structural levels** (L1 structure, L3 symmetry, L6 occasion, L7 region): a local VLM, Qwen2.5-VL-7B on one 20 GB GPU.
  - Fallback: a free-tier API model such as Gemini Flash, for cross-checks.
  - Use structured JSON with a 1-line definition of each value in the prompt.
  - Per level, the output carries `confidence` and `visual_evidence` (making the model cite what it sees cuts down invented regional labels).
  - Every level offers `unknown` / `pan-regional`; never force a guess.
- **L6 and L7 are optional levels.** They come mostly from text metadata (`label_hints`). Coverage will be partial, and P1 says so.
- **Thresholds:**
  - Per-label cut-offs are calibrated on the gold set. Starting band: accept > 0.65, reject < 0.25, review in between. Zero-shot scores are not calibrated out of the box.
  - Spot-check about 5% of high-confidence labels.
- **Review tooling:**
  - FiftyOne (local) for bulk triage, filtering by one predicted tag at a time.
  - Label Studio for the ~1,000-image gold set and the agreement study.
- **Low-res sources** (e.g. 256-px Kaggle sets) get a `low_res` flag; don't guess fine material or dot-grid labels from them.
- **Annotators are learning.** Write a visual guide (2–3 example images for each value) and run a 200-image calibration pilot before the gold set.

1. **Free priors:**
   - `label_hints` from text (L6 occasion and L7 region come mostly from text, not pixels)
   - L5 colour by pixel clustering
   - L3 symmetry by flip/rotation self-similarity (validated on the gold set)
2. **VLM draft labels:** one prompt returns a typed Pydantic JSON (every level, plus a ≤60-word `description` and a per-level `confidence`/`abstain`). Model: a cheap one (Gemini Flash, Claude Haiku, or similar). Use structured output and validate against the enum.
3. **Human verification in Label Studio** (pre-annotations imported, not an ML backend):
   - a gold set of ~1,000 images, stratified by source × predicted level
   - a second annotator on 20% of the gold set gives per-level kappa
   - annotators work blind to the model's output for that 20%
4. **Measure** VLM-vs-gold accuracy per level and decide which levels are auto-labelled with confidence thresholds and which need humans.
5. **Descriptions:** the gold set's human-corrected descriptions become the training and evaluation data for the P2 explainer.

## C6 — Data mining (what decides the models, before any training)
- Composition: source, licence tier, region, language, year, view_type, synthetic share.
- Label marginals and the **cross-level co-occurrence** (is the schema independent, or are levels redundant?), plus the long tail.
- **Frozen-feature probes per level**: linear / kNN on ConvNeXt-ImageNet, DINOv2, CLIP, SigLIP embeddings. This gives cheap evidence of which backbone and which levels are learnable, and where there's headroom (the trigger for SSL later).
- Source and domain shift: probe accuracy within-source vs cross-source; old-dataset vs new; synthetic vs real.
- UMAP coloured by level, plus label-noise candidates (kNN disagreement), reviewed **blind** and never auto-relabelled.

## Out of scope here
Training classifiers (P2), SSL, GNN/stroke models (see `IDEAS.md`).
