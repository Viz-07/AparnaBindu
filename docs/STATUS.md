# Status

**Last updated:** 2026-12-25 · **Phase:** Week 0–1 of `ROADMAP.md` (collection finishing → consolidation → curation)

## Where we are
- **P0** (14-model benchmark on the old 3,236 images) has been submitted to J. Cultural Heritage. We're waiting for reviews. Frozen in `paper/`, `analysis/`, `_results_local/`.
- **The new corpus collector** (`heritage_corpus_collector/`) is built and tested (smoke test 45/45). The full collection run is nearly done.
  - Wikimedia: 105 sources, complete.
  - Kaggle / HF / Zenodo / HTML / Europeana (69): complete.
  - Internet Archive: running.
  - Openverse (69 terms): queued after it.
- Repo cleaned 2026-12-25. Stale items were moved to `C:\Users\Dell\Downloads\kolam_archive\2026-12-25_cleanup\` (list in `MOVED.txt`).

## Running / in flight
- Background shell (started from the previous chat) runs `collect_from_config.py --types kaggle,huggingface,zenodo,html,europeana,archive_org`, then `--types openverse`.
  - Logs: `heritage_corpus_collector/logs/run_datasets.log` and `run_openverse.log`. Each ends with a line `datasets exit N` / `openverse exit N` when it finishes.
  - Check: `tail -3 heritage_corpus_collector/logs/run_openverse.log`.
  - If the shell died: rerun the same command. Completed sources are skipped via `reports/source_status.json`.

## Key numbers
- ~27.7k image files on disk under `heritage_corpus_collector/data/` (before reconcile and near-dup; includes synthetic). Source: `find data -type f ! -name '*.json'`, 2026-12-25.
- Pilot reconcile: 1,054 → 927 unique. Source: `reports/reconcile_exact.json`.
- Final per-source and per-licence numbers: **TODO after consolidation** → `reports/license_by_source.csv`, `reports/metadata_validation_report.json`.

## Next actions (in order)
1. When both logs show `exit`, run consolidation from `heritage_corpus_collector/`:
   `retry_failures.py → reconcile_exact.py → build_metadata.py → validate_images.py → validate_metadata.py → term_mining.py`.
   Put the totals by source × `best_license_family`, the synthetic share and the exclusions here.
2. Review the top of `reports/unmapped_terms.csv` with the user: candidate schema changes (flower carpet → L4, mahabali → Onam, complexity/continuity as a level?).
3. Start `CURATION.md` C1 (embeddings + relevance) and C2 (near-dup + P0 provenance recovery).
4. Commit the cleanup + harness + collector code (`data/`, `logs/` and the big metadata CSVs are gitignored). **Ask the user first.**
