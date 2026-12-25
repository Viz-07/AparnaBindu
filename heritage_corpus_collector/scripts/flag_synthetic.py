"""Mark every image of one or more sources as synthetic after collection.

Sets is_synthetic=true in the sightings rows and the JSON sidecars of those sources
(a backup of sightings.csv is written first). Then run build_metadata.py.

  python scripts/flag_synthetic.py kaggle_ar1tr0_alpona_gen [more_source_ids...]
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
csv.field_size_limit(10**9)


def main(sources: set[str]) -> None:
    sight = ROOT / "metadata" / "sightings.csv"
    shutil.copy(sight, sight.with_suffix(".csv.bak_flag_synthetic"))
    with sight.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    n_rows, files = 0, set()
    for r in rows:
        if r.get("source") in sources:
            r["is_synthetic"] = "true"
            n_rows += 1
            if r.get("file_path"):
                files.add(r["file_path"])
    with sight.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    n_side = 0
    for src in sources:
        for side in (ROOT / "data" / "raw" / src).glob("*.json"):
            d = json.loads(side.read_text(encoding="utf-8"))
            d["is_synthetic"] = "true"
            side.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
            n_side += 1
    print(f"sightings rows flagged: {n_rows}; sidecars flagged: {n_side}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(set(sys.argv[1:]))
