"""Retry items listed in metadata/collection_failures.csv by re-running their sources.

Failed items are never recorded as saved/sightings, so re-running a source retries exactly them (with the
full per-item metadata the collector builds), while everything already recorded is skipped without a
download. This script finds the sources that still have unresolved failures and re-runs only those.

Run: python scripts/retry_failures.py [--dry-run] [--max-error-age-days N]
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections import Counter

from common import ROOT
from corpus_index import get_index, normalize_url

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--config", default="config/sources.yaml")
    args = ap.parse_args()
    p = ROOT / "metadata" / "collection_failures.csv"
    if not p.exists():
        print("no failures file")
        return
    idx = get_index(ROOT / "metadata")
    pending: Counter = Counter()
    with p.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            u = normalize_url(r.get("original_url", ""))
            if not u or u in idx.by_url or (r.get("source", ""), u) in idx.source_urls:
                continue
            err = r.get("error", "")
            if "robots.txt disallows" in err or "too small" in err or "not an image" in err:
                continue  # permanent; retrying will not help
            pending[r.get("source", "")] += 1
    if not pending:
        print("nothing to retry")
        return
    print("unresolved transient failures by source:", dict(pending))
    if args.dry_run:
        return
    cmd = [sys.executable, str(ROOT / "scripts" / "collect_from_config.py"), "--config", args.config,
           "--only", ",".join(sorted(pending)), "--force", "--report", "collection_run_retry.json"]
    sys.exit(subprocess.call(cmd, cwd=str(ROOT)))


if __name__ == "__main__":
    main()
