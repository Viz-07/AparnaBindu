"""Check collected records for required provenance fields (patched).

REQUIRED failures -> exit code 1. RECOMMENDED gaps are counted as warnings (exit 1 only with --strict).
`rights_status = unknown` is reported but is not a failure: it tells you which rows still need a human decision.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter

from common import ROOT, ensure_dirs, now_iso, read_csv_rows

REQUIRED = [
    "image_id", "source", "source_type", "original_url", "source_page", "license", "rights_status",
    "download_date", "sha256", "file_path", "width", "height", "format", "bytes", "license_family",
]
RECOMMENDED = [
    "attribution", "artist", "title", "description", "date", "region", "art_form", "design_type", "shape", "tags",
    "search_term", "platform_id", "rights_evidence",
]
RIGHTS_VOCAB = {"open", "restricted", "all-rights-reserved", "permission-required", "unknown"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", default="metadata/master_metadata.csv")
    ap.add_argument("--strict", action="store_true", help="also fail on missing RECOMMENDED fields")
    ap.add_argument("--list-warnings", action="store_true", help="write recommended-field gaps row by row")
    ap.add_argument("--check-files", action="store_true", help="verify file_path exists and matches image_id")
    args = ap.parse_args()
    path = ROOT / args.metadata
    if not path.exists():
        raise SystemExit(f"[x] Missing metadata file: {path}")

    rows = read_csv_rows(path)
    problems: list[dict] = []
    warn_counts: Counter = Counter()
    rights_counts: Counter = Counter()
    seen_ids: Counter = Counter()
    rows_with_required = 0
    rows_with_warnings = 0
    for i, row in enumerate(rows, start=1):
        seen_ids[(row.get("source", ""), row.get("image_id", ""))] += 1
        req = [f for f in REQUIRED if not (row.get(f) or "").strip()]
        rec = [f for f in RECOMMENDED if not (row.get(f) or "").strip()]
        rights = (row.get("rights_status") or "").strip()
        if rights and rights not in RIGHTS_VOCAB:
            req.append(f"rights_status(invalid:{rights})")
        rights_counts[rights or "(blank)"] += 1
        if args.check_files and row.get("file_path"):
            fp = ROOT / row["file_path"]
            if not fp.exists():
                req.append("file_missing")
            elif row.get("image_id") and not fp.stem.startswith(row["image_id"]):
                req.append("file_name_mismatch")
        if req:
            rows_with_required += 1
            problems.append({"row": i, "image_id": row.get("image_id", ""), "level": "required", "missing": ";".join(req)})
        if rec:
            rows_with_warnings += 1
            warn_counts.update(rec)
            if args.list_warnings:
                problems.append({"row": i, "image_id": row.get("image_id", ""), "level": "recommended", "missing": ";".join(rec)})

    dup_ids = {k: v for k, v in seen_ids.items() if k[1] and v > 1}   # image_id is only unique PER SOURCE
    report = {
        "time": now_iso(),
        "records": len(rows),
        "records_with_missing_required": rows_with_required,
        "records_with_missing_recommended": rows_with_warnings,
        "recommended_gap_counts": dict(warn_counts),
        "rights_status_counts": dict(rights_counts),
        "duplicate_source_image_id_rows": len(dup_ids),
        "required_fields": REQUIRED,
        "recommended_fields": RECOMMENDED,
        "strict": args.strict,
    }
    # ---- licence picture for filtering decisions: unique images and sightings, per source
    fam_counts = Counter((r.get("best_license_family") or r.get("license_family") or "unknown") for r in rows)
    report["unique_images_by_best_license_family"] = dict(fam_counts.most_common())
    report["synthetic_flags"] = dict(Counter(r.get("is_synthetic") or "(blank)" for r in rows))
    sp = ROOT / "metadata" / "sightings.csv"
    if sp.exists():
        sights = read_csv_rows(sp)
        ids = {r.get("image_id") for r in rows}
        orphan = sum(1 for s in sights if s.get("canonical_image_id") not in ids)
        report["sightings"] = len(sights)
        report["sightings_without_master_row"] = orphan
        pivot: dict = {}
        fams = set()
        for srow in sights:
            src, fam = srow.get("source", ""), srow.get("license_family") or "unknown"
            fams.add(fam)
            d = pivot.setdefault(src, Counter())
            d[fam] += 1
            d["_files"] += srow.get("match_type") == "primary"
        fams = sorted(fams)
        out_dir0 = ensure_dirs()["reports"]
        with (out_dir0 / "license_by_source.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["source", "sightings", "files_stored_here"] + fams)
            for src, d in sorted(pivot.items(), key=lambda kv: -sum(v for k, v in kv[1].items() if k != "_files")):
                w.writerow([src, sum(v for k, v in d.items() if k != "_files"), d["_files"]] + [d[f] for f in fams])
    out_dir = ensure_dirs()["reports"]
    (out_dir / "metadata_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if problems:
        with (out_dir / "metadata_missing_fields.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["row", "image_id", "level", "missing"])
            w.writeheader()
            w.writerows(problems)
    print(json.dumps(report, indent=2))
    failed = rows_with_required > 0 or bool(dup_ids) or (args.strict and rows_with_warnings > 0)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
