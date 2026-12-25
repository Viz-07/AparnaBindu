# heritage_corpus_collector — agent notes

Provenance-first collector for the Kolam-family corpus. Goal: 30–50k usable images. **Every image** carries source, licence, rights and discovery metadata, so the user can filter later (for example, to find good NC datasets whose authors could be asked for access).

## Data model (invariants — do not break)
- **Content-addressed store:** `image_id = sha256(bytes)[:16]`. One file per unique image under `data/raw/<first_source>/`, with a JSON sidecar.
- **`metadata/sightings.csv`:** one row per place an image was found (any source, search term or category), with that sighting's full metadata. `match_type` ∈ primary / platform_id / url / sha256.
- **`metadata/master_metadata.csv`:** one row per unique image. `build_metadata.py` rebuilds it from the sidecars merged with the sightings, unioning list fields (`found_via_sources`, `search_terms`, `commons_categories`, `platform_tags`, `depicts`, `label_hints`, `licences_seen`). `best_license_family` is the most permissive licence seen.
- **Licences:** normalised to `license_family` (cc0, pd, by, by-sa, gfdl, other-open, by-nc, by-nc-sa, by-nd, by-nc-nd, noc-nc, arr, unknown), plus `commercial_ok`, `derivatives_ok` and `redistribution_ok` flags and `rights_evidence`.
- `is_synthetic`: "true" (from config) or "likely" (path heuristic). `exclude_terms` (Indonesian "kolam" = pond) → `metadata/excluded_items.csv`. Excluded items are kept as records but not downloaded.
- Exact copies are merged during scraping (`corpus_index.py`). Near-duplicates are handled **after** scraping (see `docs/CURATION.md`). Files are never deleted; extras go to `data/_dupes_quarantine/`.

## Pipeline
```
config/sources_curated.yaml + discovery CSVs ──build_sources.py──► config/sources.yaml (≈260 sources)
collect_from_config.py [--types/--only/--skip/--force]      # resumable; reports/source_status.json skips completed sources
retry_failures.py → reconcile_exact.py → build_metadata.py → validate_images.py → validate_metadata.py → term_mining.py
```
- Discovery: `discover_commons_categories.py`, `discover_datasets.py` (Kaggle/HF/Zenodo).
- Schema check: `label_hints.py` (weak L1–L7 priors from `config/taxonomy_keywords.yaml`) and `term_mining.py` (frequent terms missing from the schema → `reports/unmapped_terms.csv`).
- Tests: `python tests/smoke_test.py` (mock server; all checks must pass after any change to `scripts/`).

## Gotchas
- API keys: Kaggle (a KGAT_ token, mapped to KAGGLE_API_TOKEN), HF, Europeana. Openverse runs anonymously: 240-result depth, about 10 searches a day. It stops cleanly on 401/429 and resumes from `reports/checkpoints/`.
- Commons 429s: the collector uses 1920-px thumbnails, an adaptive per-host delay, and caps Retry-After at `HCC_MAX_RETRY_AFTER`.
- Env knobs: `HCC_MAX_SIDE=2048`, `HCC_MIN_FREE_GB=15`, `HCC_MAX_DATASET_GB=20`, `HCC_RUN_ID`.
- CSV appends use cross-process file locks, so collectors can run in parallel processes.
- Off-topic Commons categories are blocked in `build_sources.py` (`CATEGORY_BLOCK`): Theyyam "… kolam", Kolambugan, surnames, and so on. `wm_chita` and `wm_chowkpurana` pilot data is off-topic.
