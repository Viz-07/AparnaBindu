# Heritage corpus collector

Collects Kolam-family floor/threshold art images (kolam, rangoli, muggu, pookalam, alpona, aripan, mandana,
jhoti/chita, aipan, sanjhi, chowk purana …) **with provenance recorded at download time**, so every image can
later be cited, filtered by licence, and traced back to every place it was found.

Standalone folder: it never touches `kolam_pipeline/` or `kolam_folders/`.

## Core ideas

* **One file per unique image, one metadata row per sighting.** If the same picture is found again (another
  Commons category, another search term, another dataset), no second file is stored; a full metadata row is
  appended to `metadata/sightings.csv`. Labels implied by every sighting (e.g. *Margazhi* from one category,
  *Pulli* from another) are therefore kept.
* Copies are detected **before download** (same platform id or URL from any source) and **after download**
  (same SHA-256 of the bytes). Near-duplicates (resized/cropped/re-encoded) are a separate, later step.
* **Nothing is filtered out for licence reasons.** Every row carries the licence text, a normalised
  `license_family` and `commercial_ok / derivatives_ok / redistribution_ok` flags, so you decide later.
* Nothing is ever deleted: exact copies from older runs are moved to `data/_dupes_quarantine/`.

## Workflow

```bash
pip install -r requirements.txt          # + kaggle, pyarrow for parquet datasets

# 1. vocabulary -> discovery -> source registry (re-run whenever you add terms)
python scripts/discover_commons_categories.py   # reports/commons_category_candidates.csv
python scripts/discover_datasets.py             # reports/dataset_candidates.csv (Kaggle, HF, Zenodo)
python scripts/build_sources.py                 # writes config/sources.yaml

# 2. collect (resumable; completed sources are skipped, recorded items are never re-downloaded)
python scripts/collect_from_config.py --types wikimedia            # one process per host group can run
python scripts/collect_from_config.py --types kaggle,huggingface,zenodo,html,europeana,archive_org
python scripts/collect_from_config.py --types openverse            # anonymous quota: 10 searches/day
python scripts/retry_failures.py                                    # re-run sources with transient failures

# 3. consolidate + check
python scripts/reconcile_exact.py      # one file per SHA-256 (needed after parallel runs)
python scripts/build_metadata.py       # master table, fields merged over sightings, label hints
python scripts/validate_images.py
python scripts/validate_metadata.py    # + reports/license_by_source.csv
python scripts/term_mining.py          # reports/unmapped_terms.csv: terms the L1-L7 schema misses
```

Useful flags: `--only id1,id2`, `--skip id`, `--force` (redo complete sources), `--report name.json`.
Environment knobs: `HCC_MAX_SIDE` (stored longest side, default 2048), `HCC_COMMONS_THUMB` (1920),
`HCC_MIN_FREE_GB` (stop below, default 15), `HCC_REQUEST_DELAY` (per host, default 0.5 s),
`HCC_MAX_DATASET_GB` (20), `HCC_MAX_RETRY_AFTER` (600 s; longer waits stop that source instead).

## Files

| file | what |
|---|---|
| `config/search_terms.yaml` | multilingual terms (en/ta/te/kn/ml/hi/mr/gu/bn/or), art form + region per term, global `exclude_terms` (Indonesian/Malay *kolam* = pond/pool) |
| `config/sources_curated.yaml` | hand-written HTML gallery sources |
| `config/sources.yaml` | **generated** registry (do not hand-edit) |
| `config/taxonomy_keywords.yaml` | L1–L7 multi-hot schema → keywords (label hints, term mining) |
| `metadata/master_metadata.csv` | one row per stored image; merged columns `found_via_sources`, `search_terms`, `all_titles`, `licences_seen`, `license_families_seen`, `best_license_family`, `n_sightings`, `label_hints` |
| `metadata/sightings.csv` | every place an image was found, full metadata, `match_type` = primary / platform_id / url / sha256 |
| `metadata/excluded_items.csv` | items matching an exclude term (not downloaded), full metadata |
| `metadata/collection_failures.csv` | per-item errors |
| `reports/dataset_cards/` | raw dataset cards/records (Kaggle, HF, Zenodo) for citation |
| `reports/source_status.json` | complete / partial per source (resume state) |
| `reports/checkpoints/` | Openverse page checkpoints |
| `reports/license_by_source.csv` | licence families per source |
| `reports/term_frequency.csv`, `unmapped_terms.csv`, `term_cooccurrence.csv` | schema coverage |

Main metadata columns: identity (`source`, `original_url`, `download_url`, `source_page`, `platform_id`),
rights (`license`, `license_url`, `license_family`, `commercial_ok`, `derivatives_ok`, `redistribution_ok`,
`rights_status`, `rights_holder`, `rights_evidence`, `attribution`, `artist`), time (`uploader`, `upload_date`,
`date_taken`), text (`title`, `description`, `tags`, `platform_tags`, `commons_categories`, `depicts` (Wikidata
labels in Indian languages), `search_term`, `search_lang`), datasets (`dataset_id`, `dataset_version`,
`dataset_licence`, `dataset_doi`, `dataset_citation`, `upstream_source`), flags (`is_synthetic` true/likely),
file (`sha256` of downloaded bytes, `file_sha256`, size, `original_width/height`, `resized`, `phash`,
`exif_camera`, `exif_datetime`, `has_gps` – no coordinates stored), run (`collection_run_id`, `collector_version`).

## Keys

`.env` (this folder or the parent): `EUROPEANA_API_KEY`, `KAGGLE_API_KEY` (a `KGAT_…` token works),
`KAGGLE_USERNAME`, `HUGGINGFACE_API_KEY`. Optional: `OPENVERSE_API_TOKEN` (lifts the 10-searches/day anonymous
quota), `FLICKR_API_KEY` (not wired yet), `HERITAGE_COLLECTOR_USER_AGENT`.

## Do not scrape

Pinterest, Instagram, Facebook, personal artist pages, or rights-reserved/request-only sites
(ikolam.com, rangolidesigns.net, vinnskolam.com, rangoliworld.org, telugusampada.com) without permission.
HTML collection respects robots.txt and only handles static HTML.

## Known limits

* Commons categories named like floor art but meaning something else are blocked in `build_sources.py`
  (Kerala Theyyam “… kolam” masks, Rangoli Gardens, *Emesis mandana* butterflies, people’s names).
  Full-text searches can still return such items; check `relevance` before training.
* Openverse without a token: 240 results per query and 10 searches/day.
* Near-duplicate detection (crops, perspective) is not done here.
