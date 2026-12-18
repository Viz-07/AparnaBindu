# Paper build notes

This directory contains the manuscript source, compiled PDF, figures, and supporting tables.

- `manuscript.md` — editable source (headings, prose, pipe tables, image blocks, captions).
- `manuscript.tex` — generated ASCII LaTeX (do not edit by hand; regenerate from Markdown).
- `manuscript.pdf` — 28-page compiled draft (MiKTeX/pdfLaTeX; no overfull boxes).
- `figures/` — 13 manuscript figures plus two standalone t-SNE panels.
- `tables/` — machine-readable supporting tables and auditable image lists.
- `asset_guide.md` — figure/table/caption guide, verified headline numbers, framing rules,
  limitations, and the human-only submission checklist.

## Rebuild

From the repository root:

```powershell
.\.venv\Scripts\python.exe analysis\build_manuscript_tex.py
$env:PATH = "C:\Users\Dell\AppData\Local\Programs\MiKTeX\miktex\bin\x64;$env:PATH"
Push-Location paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
Pop-Location
```

Regenerate the refined seed-stability and per-class-recall figures with:

```powershell
.\.venv\Scripts\python.exe analysis\refine_paper_figs.py
```

## Before submission (author-only)

- Fill author names, affiliations, corresponding-author e-mail, CRediT roles, funding,
  competing-interests confirmation, and the target journal's AI-use statement.
- Archive code, split manifests, duplicate-group mapping, predictions, and checkpoints; insert the
  repository URL/DOI in the Data and code availability statement.
- Confirm source-image attribution/licences and any journal-specific formatting, cover letter,
  and submission requirements.
- See `asset_guide.md` for the full checklist and framing constraints (no published SOTA numbers
  in results tables, re-implementations labelled as such, dataset/split/metrics framed as
  evaluation infrastructure).
