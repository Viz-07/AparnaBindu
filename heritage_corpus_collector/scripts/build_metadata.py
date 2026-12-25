"""Rebuild metadata/master_metadata.csv: one row per stored file, multi-valued fields merged over sightings.

Inputs : per-image sidecars (data/raw/**/<image_id>.json) = the first sighting's full record
         metadata/sightings.csv                           = every place each image was found
Outputs: metadata/master_metadata.csv   (META_FIELDS + merged columns below)
         metadata/source_manifest.csv   (per source x licence family counts, sightings included)

Merged columns (union over all sightings of the image, " | "-separated):
  found_via_sources, search_terms, all_titles, platform_tags, commons_categories, depicts, tags,
  licences_seen, license_families_seen, source_pages, n_sightings,
  best_license_family  (most permissive family seen; the image may be usable under that sighting's terms)
  is_synthetic         (true if any sighting says so)
If config/taxonomy_keywords.yaml exists, label_hints is recomputed from the merged text (see label_hints.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from common import ROOT, ensure_dirs
from collect import LIST_SEP, META_FIELDS

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

MERGED = ["found_via_sources", "search_terms", "all_titles", "source_pages", "licences_seen",
          "license_families_seen", "best_license_family", "n_sightings"]
FIELDS = META_FIELDS + MERGED

# most permissive first
FAMILY_RANK = ["cc0", "pd", "by", "other-open", "gfdl", "by-sa", "by-nd", "noc-nc", "by-nc", "by-nc-sa",
               "by-nc-nd", "arr", "unknown"]


def collect_sidecars(raw_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(raw_dir.rglob("*.json")):  # sidecars are <image_id>.json next to the image
        if "_dupes_quarantine" in p.parts or p.parts[-2].startswith("_"):
            continue
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rec, dict) and "image_id" in rec:
            if not rec.get("relevance"):
                rec["relevance"] = "unreviewed"
            rows.append(rec)
    return rows


def read_sightings(meta_dir: Path) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    p = meta_dir / "sightings.csv"
    if p.exists():
        with p.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by[r.get("canonical_image_id") or r.get("image_id", "")].append(r)
    return by


def _union(values) -> str:
    out, seen = [], set()
    for v in values:
        for part in str(v or "").split(LIST_SEP):
            part = part.strip()
            if part and part.lower() not in seen:
                seen.add(part.lower())
                out.append(part)
    return LIST_SEP.join(out)


def merge(rec: dict, sights: list[dict]) -> dict:
    allr = [rec] + sights
    r = dict(rec)
    for k in ("platform_tags", "commons_categories", "depicts", "tags"):
        r[k] = _union(x.get(k, "") for x in allr)
    r["found_via_sources"] = _union(x.get("source", "") for x in allr)
    r["search_terms"] = _union(x.get("search_term", "") for x in allr)
    r["all_titles"] = _union(x.get("title", "") for x in allr)
    r["source_pages"] = _union(x.get("source_page", "") for x in allr)
    r["licences_seen"] = _union(x.get("license", "") for x in allr)
    fams = [x.get("license_family", "") or "unknown" for x in allr]
    r["license_families_seen"] = _union(fams)
    r["best_license_family"] = min(fams, key=lambda f: FAMILY_RANK.index(f) if f in FAMILY_RANK else len(FAMILY_RANK))
    r["n_sightings"] = len({x.get("sighting_id") for x in sights if x.get("sighting_id")}) or 1
    if any(str(x.get("is_synthetic", "")).lower() == "true" for x in allr):
        r["is_synthetic"] = "true"
    return r


def summarize_sources(sight_rows: list[dict], canon: dict[str, dict]) -> list[dict]:
    seen: dict[tuple, dict] = {}
    for r in sight_rows:
        key = (r.get("source", ""), r.get("source_type", ""), r.get("license_family", "") or "unknown",
               r.get("rights_status", ""))
        s = seen.setdefault(key, {"source": key[0], "source_type": key[1], "license_family": key[2],
                                  "rights_status": key[3], "sightings": 0, "files_stored_here": 0,
                                  "total_bytes": 0, "first_seen": r.get("sighting_time", "")})
        s["sightings"] += 1
        if r.get("match_type") == "primary":
            s["files_stored_here"] += 1
            try:
                s["total_bytes"] += int((canon.get(r.get("canonical_image_id"), {}) or {}).get("bytes", 0) or 0)
            except Exception:
                pass
        d = r.get("sighting_time", "")
        if d and (not s["first_seen"] or d < s["first_seen"]):
            s["first_seen"] = d
    return sorted(seen.values(), key=lambda x: (x["source"], x["license_family"]))


def _write(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    args = ap.parse_args()
    dirs = ensure_dirs()
    rows = collect_sidecars(ROOT / args.raw_dir)
    if not rows:
        print("No sidecar JSON files found.")
        return
    sights = read_sightings(dirs["metadata"])
    merged = [merge(r, sights.get(r["image_id"], [])) for r in rows]
    kw = ROOT / "config" / "taxonomy_keywords.yaml"
    if kw.exists():
        try:
            from label_hints import HintMatcher

            hm = HintMatcher(kw)
            for r in merged:
                r["label_hints"] = json.dumps(hm.hints(r), ensure_ascii=False)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] label hints skipped: {e}")
    from provenance_utils import file_lock

    with file_lock(dirs["metadata"] / "master_metadata.csv"):
        _write(dirs["metadata"] / "master_metadata.csv", merged, FIELDS)
    all_sight = [s for lst in sights.values() for s in lst]
    canon = {r["image_id"]: r for r in rows}
    _write(dirs["metadata"] / "source_manifest.csv", summarize_sources(all_sight, canon),
           ["source", "source_type", "license_family", "rights_status", "sightings", "files_stored_here",
            "total_bytes", "first_seen"])
    print(f"Wrote {len(merged)} records ({len(all_sight)} sightings) to {dirs['metadata'] / 'master_metadata.csv'}")


if __name__ == "__main__":
    main()
