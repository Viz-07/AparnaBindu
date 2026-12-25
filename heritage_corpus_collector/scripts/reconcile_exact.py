"""Make the store hold ONE file per SHA-256 and turn every extra copy into a sighting row.

Used for (a) migrating the pilot collection to the sightings schema and (b) cleaning up after parallel
collectors, which cannot see each other's in-memory index and may store the same bytes twice.

For each group of master rows sharing a sha256:
  * the earliest-downloaded row stays canonical (its file stays where it is),
  * every other row becomes a sighting (match_type=sha256, full metadata kept) pointing at the canonical file,
  * extra files + sidecars are MOVED to data/_dupes_quarantine/<source>/ (never deleted).
Every canonical row also gets a "primary" sighting if it does not have one yet.
Old-schema rows are migrated: licence family/flags, platform_id, search_term, is_synthetic.

Run: python scripts/reconcile_exact.py [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from common import ROOT, ensure_dirs, load_yaml, now_iso
from collect import META_FIELDS, script_lang
from corpus_index import SIGHTING_PREFIX, _platform_id_from_row, sighting_id
from provenance_utils import file_lock, license_family, license_flags

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def read_rows(p: Path) -> list[dict]:
    if not p.exists():
        return []
    with p.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(p: Path, rows: list[dict], fields: list[str]) -> None:
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    tmp.replace(p)


def migrate(row: dict, synthetic_sources: set[str]) -> dict:
    r = {k: row.get(k, "") for k in META_FIELDS}
    for k, v in row.items():  # keep any unexpected columns
        if k not in r and k:
            r[k] = v
    try:
        extra = json.loads(row.get("extra") or "{}")
    except Exception:
        extra = {}
    if not r.get("license_family"):
        r["license_family"] = license_family(r.get("license", ""), r.get("license_url") or extra.get("license_url", ""))
    if not r.get("license_url") and extra.get("license_url"):
        r["license_url"] = extra["license_url"]
    for k, v in license_flags(r["license_family"]).items():
        r[k] = r.get(k) or v
    r["platform_id"] = r.get("platform_id") or _platform_id_from_row(row)
    if not r.get("platform_id") and r.get("source_type") in ("kaggle", "huggingface"):
        r["platform_id"] = f"{'kaggle' if r['source_type'] == 'kaggle' else 'hf'}:{r.get('original_url', '').split('://', 1)[-1]}"
    if not r.get("search_term"):
        if extra.get("commons_category"):
            r["search_term"] = f"Category:{extra['commons_category']}"
        elif extra.get("query"):
            r["search_term"] = extra["query"]
    if r.get("search_term") and not r.get("search_lang"):
        r["search_lang"] = script_lang(r["search_term"])
    if not r.get("tags") and extra.get("folder"):
        r["tags"] = " | ".join(s for s in str(extra["folder"]).split("/") if s)
    if not r.get("is_synthetic"):
        r["is_synthetic"] = "true" if r.get("source") in synthetic_sources else ""
    if not r.get("download_url") and r.get("original_url", "").startswith("http"):
        r["download_url"] = r["original_url"]
    if not r.get("file_sha256"):
        r["file_sha256"] = r.get("sha256", "")
    if not r.get("rights_evidence"):
        r["rights_evidence"] = "legacy_pilot"
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default="config/sources.yaml")
    args = ap.parse_args()
    dirs = ensure_dirs()
    meta = dirs["metadata"]
    cfg = load_yaml(ROOT / args.config) if (ROOT / args.config).exists() else {}
    synthetic = {s.get("id") for s in cfg.get("sources", []) if s.get("is_synthetic")}
    synthetic |= {"kaggle_pulli_kolam", "hf_kolam_text_to_image"}

    master_p, sight_p = meta / "master_metadata.csv", meta / "sightings.csv"
    with file_lock(master_p), file_lock(sight_p):
        master = [migrate(r, synthetic) for r in read_rows(master_p)]
        sightings = read_rows(sight_p)
        have_sid = {s.get("sighting_id") for s in sightings}

        groups: dict[str, list[dict]] = defaultdict(list)
        for r in master:
            groups[r.get("sha256", "") or r.get("file_path", "")].append(r)
        canon_rows, moved, new_sightings = [], 0, 0
        qroot = ROOT / "data" / "_dupes_quarantine"
        for sha, rows in groups.items():
            rows.sort(key=lambda r: (r.get("download_date", ""), r.get("file_path", "")))
            keep = rows[0]
            canon_rows.append(keep)
            all_rows = [(keep, "primary")] + [(r, "sha256") for r in rows[1:]]
            for r, mtype in all_rows:
                sid = sighting_id(r.get("source", ""), r.get("original_url", ""), r.get("platform_id", ""))
                if sid in have_sid:
                    continue
                s = dict(r, sighting_id=sid, canonical_image_id=keep["image_id"], match_type=mtype,
                         sighting_time=r.get("download_date") or now_iso(), image_id=keep["image_id"],
                         file_path=keep["file_path"], dropped_copy=r.get("file_path") if mtype != "primary" else "")
                sightings.append(s)
                have_sid.add(sid)
                new_sightings += 1
            for r in rows[1:]:
                src = ROOT / r["file_path"]
                if r["file_path"] == keep["file_path"] or not src.exists():
                    continue
                dst = qroot / Path(r["file_path"]).parent.name / src.name
                moved += 1
                if args.dry_run:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                side = src.with_suffix(".json")
                if side.exists():
                    shutil.move(str(side), str(dst.with_suffix(".json")))

        print(f"master rows {len(master)} -> canonical {len(canon_rows)}; new sightings {new_sightings}; "
              f"files moved to quarantine {moved}")
        if args.dry_run:
            return
        extra_cols = [c for c in {k for r in sightings for k in r} if c not in SIGHTING_PREFIX + META_FIELDS]
        write_rows(master_p, canon_rows, META_FIELDS)
        write_rows(sight_p, sightings, SIGHTING_PREFIX + META_FIELDS + sorted(extra_cols))
        for r in canon_rows:  # refresh sidecars with migrated fields
            p = ROOT / r["file_path"]
            if p.exists():
                p.with_suffix(".json").write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
    (dirs["reports"] / "reconcile_exact.json").write_text(json.dumps(
        {"time": now_iso(), "master_before": len(master), "canonical": len(canon_rows),
         "new_sightings": new_sightings, "moved": moved}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
