"""Weak multi-hot label hints from text, using config/taxonomy_keywords.yaml.

Hints are PRIORS for annotation, not labels: they come from titles, descriptions, tags, categories,
depicts, search terms and dataset folder names, which are often noisy or about the whole page.

Library use (build_metadata.py):  HintMatcher(path).hints(row) -> {"L2_motif": ["peacock"], ...}
CLI: python scripts/label_hints.py  -> rewrites label_hints in master_metadata.csv and writes
     reports/label_hint_coverage.csv (how many images get >=1 hint per level / per value)
"""
from __future__ import annotations

import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import yaml

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

TEXT_FIELDS = ("title", "all_titles", "description", "tags", "platform_tags", "commons_categories", "depicts",
               "search_term", "search_terms", "art_form")


def norm(text: str) -> str:
    t = unicodedata.normalize("NFC", str(text or "")).lower()
    t = t.replace("_", " ")
    return re.sub(r"\s+", " ", t)


class HintMatcher:
    def __init__(self, path: Path) -> None:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        self.levels: dict[str, dict[str, list[str]]] = cfg.get("levels", {})
        self.patterns: list[tuple[str, str, re.Pattern, str]] = []
        for level, values in self.levels.items():
            for value, kws in values.items():
                for kw in kws or []:
                    k = norm(kw)
                    # word boundaries for Latin; plain substring for Indic scripts (combining marks break \b)
                    pat = re.compile(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])") if k.isascii() else re.compile(re.escape(k))
                    self.patterns.append((level, value, pat, k))

    def text_of(self, row: dict) -> str:
        return norm(" | ".join(str(row.get(f, "")) for f in TEXT_FIELDS))

    def hints(self, row: dict) -> dict[str, list[str]]:
        text = self.text_of(row)
        out: dict[str, set] = {}
        for level, value, pat, _k in self.patterns:
            if pat.search(text):
                out.setdefault(level, set()).add(value)
        return {k: sorted(v) for k, v in sorted(out.items())}

    def all_keywords(self) -> dict[str, tuple[str, str]]:
        return {k: (level, value) for level, value, _p, k in self.patterns}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    hm = HintMatcher(root / "config" / "taxonomy_keywords.yaml")
    p = root / "metadata" / "master_metadata.csv"
    with p.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        rows = list(rd)
    if "label_hints" not in fields:
        fields.append("label_hints")
    lvl, val = Counter(), Counter()
    for r in rows:
        h = hm.hints(r)
        r["label_hints"] = json.dumps(h, ensure_ascii=False)
        for level, values in h.items():
            lvl[level] += 1
            for v in values:
                val[(level, v)] += 1
    from provenance_utils import file_lock

    with file_lock(p):
        tmp = p.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        tmp.replace(p)
    out = root / "reports" / "label_hint_coverage.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["level", "value", "n_images", "share_of_images"])
        n = max(1, len(rows))
        for level in hm.levels:
            w.writerow([level, "(any)", lvl[level], f"{lvl[level] / n:.3f}"])
            for value in hm.levels[level]:
                w.writerow([level, value, val[(level, value)], f"{val[(level, value)] / n:.3f}"])
    print(f"label hints for {len(rows)} images; coverage -> {out}")
    for level in hm.levels:
        print(f"  {level:14} {lvl[level]:6d} images with >=1 hint")


if __name__ == "__main__":
    main()
