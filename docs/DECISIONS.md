# Decision log
Format: `date — decision — why — (decided by)`. Append only. Check this file before re-opening a question.

- 2026-12 — P0 is framed as a benchmark/operating-points study, not a new model; ConvNeXt-Tiny ≈ hybrid — the data didn't support a SOTA claim — (user + agent)
- 2026-12 — P0 sent to J. Cultural Heritage in Word format, mainly to get reviews — the user doesn't expect acceptance — (user)
- 2026-12-25 — Build a new provenance-first corpus (target 30–50k after cleaning) instead of reusing the source-less 3,236 — the dataset references in P0 couldn't be cited — (user)
- 2026-12-25 — Collect maximally now; filter by licence and relevance later; record full rights for every image, including NC/unknown — a strong NC dataset could be obtained by asking its authors — (user)
- 2026-12-25 — One file per unique image, but every sighting's metadata is kept and merged; never delete labels or sources — labels come from all sightings (e.g. "Margazhi" = occasion, "Pulli" = structure) — (user)
- 2026-12-25 — Exact duplicates are merged during scraping; near-duplicates after scraping, with calibrated thresholds — a wrong threshold mid-scrape would silently lose images, and the best copy isn't known yet — (user + agent)
- 2026-12-25 — Synthetic Kaggle/HF sets are kept but flagged `is_synthetic` — (user)
- 2026-12-25 — Multi-hot L1–L7 schema; term mining tests whether it holds — (user)
- 2026-12-25 — No SSL model yet: curate the dataset, run data analysis/mining, then choose models — evidence first — (user)
- 2026-12-25 — 12-week window for papers (P1 corpus+labelling, P2 classification+explanation); afterwards only revisions — (user)
- 2026-12-25 — Lightweight harness: CLAUDE.md + docs/ + /handoff; no graphify or skill packs — avoid bloat — (user + agent)
- 2026-12-25 — Repo cleanup moves items to `../kolam_archive/2026-12-25_cleanup/` (see MOVED.txt) instead of deleting them — reversible — (agent, user asked for cleanup)
- 2026-12-25 — Feature-branch workflow: push `chore/repo-cleanup-harness`, `feat/corpus-collector`, `paper0/joch-submission`; local work on `dev/integration`; no datasets on GitHub — too many commits on main; repo size — (user)
- 2026-12-25 — Labelling: SigLIP zero-shot for surface levels + local Qwen2.5-VL (fallback: free Gemini Flash) for structure/symmetry/occasion/region; FiftyOne triage + Label Studio gold set — no funding; local 20 GB GPU available — (user + agent)
- 2026-12-25 — L6 occasion / L7 region are optional levels, sourced mostly from text metadata — not visually determinable — (user)
- 2026-12-25 — Old `kolam_folders/` labels are unreliable (bad/default filenames); use only as relevance exemplars and relabel under L1–L7 — (user)
