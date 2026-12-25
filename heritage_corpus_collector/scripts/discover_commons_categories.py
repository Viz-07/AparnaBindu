"""Find Wikimedia Commons categories for every term in config/search_terms.yaml.

For each term: category full-text search (namespace 14) + category name prefix search.
For each candidate: file count, sub-category count (prop=categoryinfo).
Writes reports/commons_category_candidates.csv sorted by file count, with `auto_include` = the
category name itself contains a kolam-family term (non-ambiguous) and has >= 1 file.

Run: python scripts/discover_commons_categories.py
"""
from __future__ import annotations

import csv
import re

from common import ROOT, ensure_dirs, load_yaml
from collect import _wm_get, load_session

FAMILY_RE = re.compile(
    r"(kolam|kolams|rangoli|rangolis|rangoli|muggu|muggulu|rangavalli|rangoli|pookalam|pookkalam|athapoo|"
    r"alpana|alpona|aripan|aripana|mandana|mandna|chowk.?p(o|u)ra?na|sanjhi|aipan|jhoti|chita kala|muruja|"
    r"floor (art|painting|drawing|decoration)|threshold drawing|"
    r"கோலம|ரங்கோலி|ముగ్గు|రంగవల్లి|ರಂಗೋಲಿ|ರಂಗವಲ್ಲಿ|പൂക്കളം|रंगोली|रांगोळी|રંગોળી|आलपना|আলপনা|আল্পনা|ऐपण|अरिपन|मांडना)",
    re.I)
NOT_ART = re.compile(r"(kolam renang|kolam ikan|swimming|pool|pond|kolam air|kolam (?!design|art|rangoli))", re.I)


def main() -> None:
    session = load_session()
    terms = load_yaml(ROOT / "config" / "search_terms.yaml").get("terms", [])
    cands: dict[str, dict] = {}
    for t in terms:
        term = t["term"]
        for params in (
            {"action": "query", "list": "search", "srsearch": term, "srnamespace": 14, "srlimit": 100, "format": "json"},
            {"action": "query", "list": "allcategories", "acprefix": term[:1].upper() + term[1:], "aclimit": 100,
             "format": "json"},
        ):
            try:
                data = _wm_get(session, params)
            except Exception as e:  # noqa: BLE001
                print("error", term, e)
                continue
            q = data.get("query", {})
            names = [x["title"].split(":", 1)[1] for x in q.get("search", [])] + [x.get("*", "") for x in q.get("allcategories", [])]
            for n in names:
                if n and n not in cands:
                    cands[n] = {"category": n, "found_by": term, "lang": t.get("lang", ""),
                                "art_form": t.get("art_form", ""), "region": t.get("region", "")}
    names = list(cands)
    for i in range(0, len(names), 50):
        chunk = names[i:i + 50]
        data = _wm_get(session, {"action": "query", "prop": "categoryinfo", "format": "json",
                                 "titles": "|".join(f"Category:{n}" for n in chunk)})
        for p in data.get("query", {}).get("pages", {}).values():
            n = p.get("title", "").split(":", 1)[-1]
            ci = p.get("categoryinfo", {})
            if n in cands:
                cands[n].update({"files": ci.get("files", 0), "subcats": ci.get("subcats", 0),
                                 "pages": ci.get("pages", 0)})
    rows = []
    for c in cands.values():
        name = c["category"]
        c.setdefault("files", 0)
        c.setdefault("subcats", 0)
        c["family_match"] = bool(FAMILY_RE.search(name))
        c["auto_include"] = c["family_match"] and not NOT_ART.search(name) and (c["files"] > 0 or c["subcats"] > 0)
        rows.append(c)
    rows.sort(key=lambda r: (-int(r["auto_include"]), -int(r.get("files") or 0)))
    out = ensure_dirs()["reports"] / "commons_category_candidates.csv"
    fields = ["category", "files", "subcats", "pages", "family_match", "auto_include", "found_by", "lang",
              "art_form", "region"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    inc = [r for r in rows if r["auto_include"]]
    print(f"{len(rows)} candidate categories, {len(inc)} auto-included "
          f"({sum(int(r['files']) for r in inc)} files directly in them) -> {out}")


if __name__ == "__main__":
    main()
