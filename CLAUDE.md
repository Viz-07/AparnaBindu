# Kolam heritage-AI project — agent guide

Read this first, then `docs/STATUS.md` (where things stand right now). Everything else is on demand.

## What this is
Research project on Kolam / rangoli-family floor art (kolam, muggu, rangoli, alpana, pookkalam, aipan, mandana, jhoti…).
Long-term: a multi-label classifier with explanations, then an app (sketch, photo or text in → similar examples plus a description), then a heritage education site.
**Now:** a 12-week push for papers (see `docs/ROADMAP.md`). The current phase is **dataset curation and data analysis**. No SSL or new model work until the analysis says what is worth building.

## Map (active vs frozen)
| Path | Role | Touch? |
|---|---|---|
| `heritage_corpus_collector/` | **ACTIVE.** Provenance-first scraper and the new corpus (~28k raw files before dedup). It has its own `CLAUDE.md`. | yes |
| `docs/` | **ACTIVE.** STATUS, ROADMAP, CURATION plan, IDEAS backlog, DECISIONS log | update every session |
| `kolam_pipeline/` | Paper 0 benchmark code (14 models, 5-fold, seeds). Reusable for later training. | reuse; don't break |
| `analysis/`, `paper/`, `_results_local/` | **FROZEN Paper 0** (JOCH submission, under review). Figures, tables, saved predictions, weights. | only for reviewer responses |
| `kolam_folders/` | Old 12-class, 3,236-image dataset with **no recorded sources** | read-only |
| `../kolam_archive/` | Things moved out of the repo during cleanup (see `MOVED.txt`) | ignore |

## Commands
- Python: `.venv/Scripts/python.exe` (Windows, Git Bash). Set `PYTHONIOENCODING=utf-8` for scripts that print Indic text.
- Collector tests: `.venv/Scripts/python.exe heritage_corpus_collector/tests/smoke_test.py` (offline mock server; must stay green).
- Model smoke test: `.venv/Scripts/python.exe -m kolam_pipeline.models.smoke_test`.
- Paper 0 rebuild: see `paper/README.md`.

## Hard rules
- **Never delete images or metadata.** Move to a quarantine or archive and record it. Dedup merges metadata (`sightings.csv`); it never drops labels.
- **Privacy:** never print `.env` values (say only "set" or "empty"). Never send the user's name or email to external services. No GPS coordinates (only the `has_gps` flag).
- **Sources:** no Pinterest, Instagram, Facebook, Google Images, personal artist sites, or rights-reserved/request-only sites (ikolam, rangolidesigns, vinnskolam, rangoliworld, telugusampada). Respect robots.txt. Pexels and Unsplash terms forbid ML datasets.
- **Paper 0 framing** (if touched): no SOTA, "new dataset" or "first" claims. Re-implementations are labelled as such. Numbers come from `_results_local/kolam_analysis/reports/`, not from memory.
- Commit only when asked. Never commit `.env`, `data/`, or weights.

## How to work (condensed from Karpathy's guidelines)
1. **Think first.** State your assumptions. If a request has two readings, ask. Push back when a simpler path exists.
2. **Simplicity.** Write the least code that answers the question. No speculative options, frameworks or abstractions. Prefer one script that writes a CSV and a short markdown report.
3. **Surgical changes.** Edit only what the task needs. Mention dead code; don't silently refactor it.
4. **Verify.** Define success before coding (a test, a count, a report). Run it, and report real output, including failures.
5. **Analysis outputs** go to `heritage_corpus_collector/reports/` (corpus) or a dated folder. Every number in a doc names the file it came from.

## Session protocol
- **Start:** read `docs/STATUS.md`. Check `docs/DECISIONS.md` before re-opening a settled question.
- **End,** or when context runs long: run `/handoff`. It updates STATUS, DECISIONS and IDEAS so the next session can resume cold.
- New idea that's out of scope? Append it to `docs/IDEAS.md` and don't build it.
