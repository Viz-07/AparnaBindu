"""Validate downloaded images and record failures."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from common import ROOT, ensure_dirs, now_iso


def validate_all(raw_dir: Path) -> tuple[list[dict], list[dict]]:
    ok: list[dict] = []
    bad: list[dict] = []
    for p in sorted(raw_dir.rglob("*")):
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}:
            continue
        try:
            with Image.open(p) as im:
                im.load()
                width, height = im.width, im.height
                fmt = im.format or ""
            if width < 64 or height < 64:
                raise ValueError(f"too small: {width}x{height}")
            ok.append({"file": str(p.relative_to(ROOT)), "width": width, "height": height, "format": fmt})
        except Exception as e:
            bad.append({"file": str(p.relative_to(ROOT)), "error": str(e), "time": now_iso()})
    return ok, bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    args = ap.parse_args()
    dirs = ensure_dirs()
    raw_dir = ROOT / args.raw_dir
    ok, bad = validate_all(raw_dir)
    report = {
        "time": now_iso(),
        "checked": len(ok) + len(bad),
        "valid": len(ok),
        "invalid": len(bad),
    }
    (dirs["reports"] / "image_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if bad:
        import csv

        with (dirs["metadata"] / "image_validation_failures.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["file", "error", "time"])
            w.writeheader()
            w.writerows(bad)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
