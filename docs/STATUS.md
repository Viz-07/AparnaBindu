# Status

**Last updated:** 2026-12-25 · **Phase:** Week 0–1 of `ROADMAP.md` (collection done → consolidation done → curation next)

## Where we are
- **P0** (14-model benchmark on the old 3,236 images) has been submitted to J. Cultural Heritage. We're waiting for reviews. It's frozen.
- **Collection is finished.** Every source in `config/sources.yaml` ran.
  - Openverse stopped early on its anonymous quota (HTTP 429). It needs an API token, and getting one means registering an email, so ask the user first.
- **Consolidation is done:** reconcile → build_metadata → validate_images → validate_metadata → term_mining (`heritage_corpus_collector/logs/consolidate2.log`).
  - `validate_metadata` exits 1 by design: 7,932 records have no licence text (mostly Kaggle ashish369).
- **Alpona-Gen (Kaggle, 13,000 images) is mathematically generated.** Its dataset card says so. It is flagged `is_synthetic=true` via `scripts/flag_synthetic.py`, and `build_sources.py` will flag it on future runs.
- Repo cleaned and committed to feature branches. Local work happens on `dev/integration`; see the Git workflow in `CLAUDE.md`.

## Key numbers (source: `heritage_corpus_collector/metadata/master_metadata.csv`, 2026-12-25)
| | images |
|---|---|
| Unique images (exact-dedup) | **27,688** (37,825 sightings) |
| Synthetic (`true`) | 14,270: Alpona-Gen 13,000, HF text-to-image ~1,070, Kaggle pulli 118, … |
| **Non-synthetic** | **13,418** |
| ↳ open CC/PD (by-sa 1,908, by 200, cc0 105, pd 49, gfdl 1), mostly Wikimedia | **2,263** |
| ↳ "other-open" (Kaggle MIT): preygle digital line-art 3,816, rangoli-detection 348, … | 4,177 |
| ↳ unknown licence: Kaggle ashish369 web photos 6,532 (watermarks seen), archive.org, … | 6,783 |
| ↳ NC / ND / ARR | 195 |

Caveats:
- A Kaggle dataset's MIT licence doesn't prove the uploader owned the images.
- Near-duplicates haven't been removed yet, so the real unique count will drop further.
- **Gate check:** real images with clear open rights are about 2.3k, far below the 30–50k target. See "Next actions" item 2.

Term-mining top unmapped terms (`reports/unmapped_terms.csv`): color, style, floor, white, carpet, symmetrical, red, intricate, folk, flour, lines, painting, drawn, nadu, poorana/chowk purana.

## Next actions (in order)
1. Review `reports/unmapped_terms.csv` with the user, then freeze schema v1.
2. **Decide how to grow the pool of real images:**
   - **Team field photography during Margazhi (now until 14 Jan) and Pongal.** Own rights (CC BY), and ground-truth date, place and occasion give real L6/L7 labels.
   - An Openverse token (needs an email).
   - A free Flickr API key.
   - The 3 Roboflow CC BY sets.
   - Asking ashish369 / preygle about their image sources.
3. CURATION C1 (embeddings + relevance) and C2 (near-dup + P0 provenance recovery; also check how much of ashish369 overlaps the old 3,236). Run it on the local GPU box with `CUDA_VISIBLE_DEVICES=0`.
4. Assign roles:
   - Annotators: visual guide + 200-image pilot.
   - Analysts: C6 composition tables.
   - Writers: literature definitions for each L1–L7 value.
