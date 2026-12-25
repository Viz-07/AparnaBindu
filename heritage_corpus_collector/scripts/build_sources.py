"""Generate config/sources.yaml from the term list + discovery reports (reproducible source registry).

Inputs:
  config/search_terms.yaml                 terms (+ language, art form, region) and exclude_terms
  config/sources_curated.yaml              hand-written sources kept verbatim (HTML galleries, pilot datasets)
  reports/commons_category_candidates.csv  from discover_commons_categories.py
  reports/dataset_candidates.csv           from discover_datasets.py
Output:
  config/sources.yaml  (previous version backed up to config/sources.prev.yaml)

Order = rough priority: curated, Commons categories, Commons search, datasets, Europeana, archive.org, Openverse.
Run: python scripts/build_sources.py
"""
from __future__ import annotations

import csv
import hashlib
import re
import shutil

import yaml

from common import ROOT, load_yaml

# Commons categories that share a name with floor art but are something else.
CATEGORY_BLOCK = re.compile(
    r"^(Marutha|Yakshi|Bhadrakali|Kuthira|Kalan|Pakshi|Bhairavi|Kanjiramala|Gandharva) kolam$|"   # Theyyam/Padayani masks
    r"Rangoli Gardens|Videos of|Emesis|Mugguru Maratilu|Alpana Mamtaz|\(given name\)|\(surname\)|Harren Jhoti|"
    r"Kolambugan|^Kolami|Rujak|Rangoli-Metro Art Center|Kolami Wikipedia", re.I)
# big parent categories worth recursing into
DEEP = {"Rangoli": 2, "Pookkalam": 2, "Kolam": 2, "Alpana": 1, "Rangoli of India": 2, "Rangoli of Andhra Pradesh": 1}
# keep the pilot source ids so their resume state (already-recorded items) carries over
PILOT_IDS = {
    "Kolam": "wm_kolam", "Rangoli": "wm_rangoli", "Rangoli of Tamil Nadu": "wm_rangoli_tamil_nadu",
    "Rangoli of Kerala": "wm_rangoli_kerala", "Alpana": "wm_alpana", "Pookkalam": "wm_pookkalam",
    "Samkranthi Muggulu": "wm_samkranthi_muggulu", "Rangoli of Andhra Pradesh": "wm_rangoli_andhra",
    "Rangoli of Karnataka": "wm_rangoli_karnataka", "Rangoli of Maharashtra": "wm_rangoli_maharashtra",
    "Rangoli of Odisha": "wm_rangoli_odisha", "Rangoli of Assam": "wm_rangoli_assam",
    "Rangoli of Himachal Pradesh": "wm_rangoli_himachal", "Jhoti": "wm_jhoti",
}
PILOT_SEARCH_IDS = {"pulli kolam": "wm_pulli_kolam_search", "margazhi kolam": "wm_margazhi_kolam_search",
                    "muggu": "wm_muggu_search", "aipan": "wm_aipan_search"}
DATASET_BLOCK = {"zenodo": {"10348664", "14662424", "16570628", "18704620", "20336461", "23022904", "3449866",
                            "4742876", "8123319"}}  # 3-D model, butterfly figures, software (see dataset_candidates.csv)
SYNTHETIC_DATASETS = {"seshadrisivakumar/one-stroke-dotted-pulli-kolam", "sumit-06/kolam-text-to-image",
                      "sumit-06/kolam-text-to-image-2", "sumit-06/kolam-text-to-image-3",
                      "ar1tr0/alpona-gen"}  # card: "generated synthetically", 13,000 images


def slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    if not s or not text.isascii():
        s = (s + "_" if s else "") + hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return s[:60]


def read_csv(name: str) -> list[dict]:
    p = ROOT / "reports" / name
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    terms_cfg = load_yaml(ROOT / "config" / "search_terms.yaml")
    terms = terms_cfg.get("terms", [])
    curated = (load_yaml(ROOT / "config" / "sources_curated.yaml") or {}).get("sources", [])
    sources: list[dict] = list(curated)
    used = {s["id"] for s in sources}

    def add(spec: dict) -> None:
        if spec["id"] in used:
            return
        used.add(spec["id"])
        sources.append(spec)

    # ---- Wikimedia Commons categories
    for c in read_csv("commons_category_candidates.csv"):
        name = c["category"]
        if c.get("auto_include") != "True" or CATEGORY_BLOCK.search(name):
            continue
        add({"id": PILOT_IDS.get(name, f"wm_cat_{slug(name)}"), "type": "wikimedia", "category": name,
             "subcategory_depth": DEEP.get(name, 0), "limit": 0, "art_form": c.get("art_form", ""),
             "region": c.get("region", ""), "license": "", "source_url": f"https://commons.wikimedia.org/wiki/Category:{name.replace(' ', '_')}"})
    # ---- Wikimedia Commons full-text search (finds files outside the categories)
    for t in terms:
        if t.get("ambiguous"):
            continue
        add({"id": PILOT_SEARCH_IDS.get(t["term"], f"wm_search_{slug(t['term'])}"), "type": "wikimedia",
             "query": t["term"], "limit": 0, "art_form": t.get("art_form", ""), "region": t.get("region", "")})
    # ---- datasets
    for d in read_csv("dataset_candidates.csv"):
        if d.get("auto_include") != "True" or d["id"] in DATASET_BLOCK.get(d["platform"], set()):
            continue
        base = {"limit": 0, "art_form": "", "region": "", "license": d.get("licence", "")}
        if d["id"] in SYNTHETIC_DATASETS:
            base["is_synthetic"] = True
        if d["platform"] == "kaggle":
            sid = "kaggle_pulli_kolam" if d["id"] == "seshadrisivakumar/one-stroke-dotted-pulli-kolam" else f"kaggle_{slug(d['id'])}"
            add(dict(base, id=sid, type="kaggle", dataset=d["id"]))
        elif d["platform"] == "huggingface":
            sid = "hf_kolam_text_to_image" if d["id"] == "sumit-06/kolam-text-to-image" else f"hf_{slug(d['id'])}"
            add(dict(base, id=sid, type="huggingface", repo_id=d["id"]))
        elif d["platform"] == "zenodo":
            add(dict(base, id=f"zenodo_{d['id']}", type="zenodo", record_id=d["id"]))
    # ---- Europeana (key available): every non-ambiguous term
    for t in terms:
        if not t.get("ambiguous"):
            add({"id": f"eu_{slug(t['term'])}", "type": "europeana", "query": t["term"], "limit": 0,
                 "art_form": t.get("art_form", ""), "region": t.get("region", "")})
    # ---- Internet Archive: one OR-query over the English art-form names
    en = sorted({t["term"] for t in terms if t.get("lang") == "en" and not t.get("ambiguous") and len(t["term"].split()) <= 2})
    add({"id": "archive_org_floor_art", "type": "archive_org", "query": " OR ".join(f'"{x}"' for x in en),
         "limit": 0, "max_files_per_item": 200})
    # ---- Openverse last: anonymous quota is 10 searches/day; checkpoints resume across days
    for t in terms:
        if not t.get("ambiguous"):
            add({"id": f"ov_{slug(t['term'])}", "type": "openverse", "query": t["term"], "limit": 0,
                 "art_form": t.get("art_form", ""), "region": t.get("region", "")})

    out = {"defaults": {"exclude_terms": terms_cfg.get("exclude_terms", [])}, "sources": sources}
    dst = ROOT / "config" / "sources.yaml"
    if dst.exists():
        shutil.copy(dst, ROOT / "config" / "sources.prev.yaml")
    header = ("# GENERATED by scripts/build_sources.py - edit config/search_terms.yaml or config/sources_curated.yaml\n"
              "# and re-run instead of editing this file by hand.\n")
    dst.write_text(header + yaml.safe_dump(out, allow_unicode=True, sort_keys=False, width=120), encoding="utf-8")
    by_type: dict[str, int] = {}
    for s in sources:
        by_type[s["type"]] = by_type.get(s["type"], 0) + 1
    print(f"wrote {len(sources)} sources -> {dst}: {by_type}")


if __name__ == "__main__":
    main()
