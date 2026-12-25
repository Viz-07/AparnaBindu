"""Run collectors from config/sources.yaml.

Per-source YAML keys (all optional unless noted):
  id, type (required), limit, art_form, region, design_type, shape,
  license, rights_status,            # fallback licence text / declared rights (most restrictive wins)
  is_synthetic,                      # true for generated/synthetic datasets
  exclude_terms,                     # list; merged with defaults.exclude_terms (see below)
  query, category, subcategory_depth, max_categories,            # wikimedia
  url, selectors, items, pagination, min_side, respect_robots,   # html
  input,                                        # csv
  dataset,                                      # kaggle
  repo_id, token, token_env                     # huggingface
  record_id                                     # zenodo
  query, max_files_per_item                     # archive_org
Top-level `defaults:` may hold `exclude_terms` (applied to every source unless `use_default_excludes: false`).

Limit precedence: YAML `limit` > --limit > 0 (no cap). `limit` = max items examined.

Resuming: a source that finished without truncation or error is marked complete in
reports/source_status.json and skipped on the next run (use --force to redo). Items already recorded
are skipped without any download anyway, so re-running an unfinished source is cheap.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import uuid

from common import ROOT, ensure_dirs, load_yaml, now_iso
from collect import (
    DiskFull,
    MIN_FREE_GB,
    collect_archive_org,
    collect_csv,
    collect_europeana,
    collect_huggingface,
    collect_kaggle,
    collect_openverse,
    collect_wikimedia,
    collect_zenodo,
    load_session,
    set_source_settings,
)
from exhaustive_html import collect_exhaustive_html
from provenance_utils import THROTTLE_LOG

DEFAULT_LIMIT = 0


def run_one(session, spec: dict, stats: dict) -> dict:
    typ = spec.get("type")
    source_name = spec.get("id") or typ
    limit = int(spec.get("limit", DEFAULT_LIMIT))
    meta = {
        "art_form": spec.get("art_form", ""),
        "region": spec.get("region", ""),
        "design_type": spec.get("design_type", ""),
        "shape": spec.get("shape", ""),
        "license": spec.get("license", ""),
        "rights_status": spec.get("rights_status", ""),
        "stats": stats,
    }

    if typ == "wikimedia":
        rows = collect_wikimedia(session, query=spec.get("query", ""), category=spec.get("category", ""),
                                 limit=limit, source_name=source_name,
                                 subcategory_depth=int(spec.get("subcategory_depth", 0)),
                                 max_categories=int(spec.get("max_categories", 300)), **meta)
    elif typ == "openverse":
        rows = collect_openverse(session, query=spec.get("query", ""), limit=limit, source_name=source_name, **meta)
    elif typ == "europeana":
        rows = collect_europeana(session, query=spec.get("query", ""), limit=limit, source_name=source_name, **meta)
    elif typ == "html":
        rows = collect_exhaustive_html(session, url=spec.get("url", ""), limit=limit, source_name=source_name,
                                       selectors=spec.get("selectors"), items=spec.get("items"),
                                       pagination=spec.get("pagination"), min_side=int(spec.get("min_side", 64)),
                                       respect_robots=bool(spec.get("respect_robots", True)),
                                       original_category_url=spec.get("source_url", ""), **meta)
    elif typ == "csv":
        rows = collect_csv(session, input_path=ROOT / spec.get("input", ""), source_name=source_name, limit=limit,
                           respect_robots=bool(spec.get("respect_robots", True)),
                           min_side=int(spec.get("min_side", 0)), **meta)
    elif typ == "kaggle":
        rows = collect_kaggle(dataset=spec.get("dataset", ""), limit=limit, source_name=source_name, **meta)
    elif typ == "huggingface":
        token_env = spec.get("token_env", "")
        token = spec.get("token", "")
        if not token and token_env:
            token = os.getenv(token_env, "")
        if not token:
            token = os.getenv("HF_TOKEN", "") or os.getenv("HUGGINGFACE_API_KEY", "")
        rows = collect_huggingface(repo_id=spec.get("repo_id", ""), limit=limit, source_name=source_name,
                                   token=token, **meta)
    elif typ == "zenodo":
        rows = collect_zenodo(session, record_id=str(spec.get("record_id", "")), limit=limit,
                              source_name=source_name, **meta)
    elif typ == "archive_org":
        rows = collect_archive_org(session, query=spec.get("query", ""), limit=limit, source_name=source_name,
                                   max_files_per_item=int(spec.get("max_files_per_item", 50)), **meta)
    else:
        return {"source": source_name, "status": "skipped", "reason": f"unknown type: {typ}"}
    return {"source": source_name, "status": "ok", "images": len(rows)}


def _load_status(path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except Exception:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/sources.yaml")
    ap.add_argument("--limit", type=int, default=None, help="default max items examined per source (YAML wins)")
    ap.add_argument("--only", default="", help="comma-separated source ids to run")
    ap.add_argument("--skip", default="", help="comma-separated source ids to skip")
    ap.add_argument("--types", default="", help="comma-separated source types to run (e.g. wikimedia,europeana)")
    ap.add_argument("--force", action="store_true", help="re-run sources already marked complete")
    ap.add_argument("--sleep-between-sources", type=float, default=0.0)
    ap.add_argument("--report", default="", help="report file name in reports/ (default collection_run_<types>.json)")
    args = ap.parse_args()

    cfg = load_yaml(ROOT / args.config)
    sources = cfg.get("sources", [])
    defaults = cfg.get("defaults", {}) or {}
    if not sources:
        print("No sources configured.")
        return
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    types = {s.strip() for s in args.types.split(",") if s.strip()}
    run_id = os.getenv("HCC_RUN_ID") or time.strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]
    os.environ["HCC_RUN_ID"] = run_id
    session = load_session()
    out_dir = ensure_dirs()["reports"]
    report_path = out_dir / (args.report or (f"collection_run_{'_'.join(sorted(types))}.json" if types else "collection_run.json"))
    status_path = out_dir / "source_status.json"
    results = []
    stop_all = False
    for spec in sources:
        spec = dict(spec)
        sid = spec.get("id", "")
        if (only and sid not in only) or sid in skip or (types and spec.get("type") not in types):
            continue
        status = _load_status(status_path)
        if not args.force and status.get(sid, {}).get("status") == "complete":
            print(f"[skip] {sid}: already complete ({status[sid].get('time')})")
            continue
        free_gb = shutil.disk_usage(ROOT).free / 1e9
        if free_gb < MIN_FREE_GB:
            print(f"[stop] only {free_gb:.1f} GB free")
            break
        spec.setdefault("limit", args.limit if args.limit is not None else DEFAULT_LIMIT)
        excludes = list(spec.get("exclude_terms", []) or [])
        if spec.get("use_default_excludes", True):
            excludes += list(defaults.get("exclude_terms", []) or [])
        fields = {}
        if "is_synthetic" in spec:
            fields["is_synthetic"] = bool(spec["is_synthetic"])
        set_source_settings(fields=fields, exclude_terms=excludes)
        stats: dict = {}
        t0 = time.time()
        n_throttle = len(THROTTLE_LOG)
        print(f"[run] {sid} ({spec.get('type')}) started {now_iso()}", flush=True)
        try:
            result = run_one(session, spec, stats)
        except DiskFull as e:
            result = {"source": sid, "status": "stopped", "error": str(e)}
            stop_all = True
        except Exception as e:  # noqa: BLE001 - one broken source must not stop the others
            result = {"source": sid, "status": "failed", "error": f"{type(e).__name__}: {e}"}
        result.update({"type": spec.get("type"), "limit": spec["limit"], "stats": stats, "run_id": run_id,
                       "seconds": round(time.time() - t0, 1), "time": now_iso(),
                       "throttle_events": len(THROTTLE_LOG) - n_throttle})
        results.append(result)
        print(json.dumps({k: v for k, v in result.items() if k != "stats"}), flush=True)
        print("   stats:", json.dumps({k: v for k, v in stats.items() if k != "scope_names"}), flush=True)
        complete = (result.get("status") == "ok" and not stats.get("truncated_by_limit")
                    and not str(stats.get("stopped_reason", "")).startswith(("HTTP 429", "HTTP 401", "HTTP 403", "error")))
        status = _load_status(status_path)
        status[sid] = {"status": "complete" if complete else "partial", "time": now_iso(), "run_id": run_id,
                       "result": result.get("status"), "saved": stats.get("saved", 0),
                       "sightings": stats.get("sightings", 0) + stats.get("duplicates", 0),
                       "error": result.get("error", stats.get("stopped_reason", ""))}
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        report_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        if stop_all:
            print("[stop] disk guard triggered; stopping all sources")
            break
        if args.sleep_between_sources:
            time.sleep(args.sleep_between_sources)

    report_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    if THROTTLE_LOG:
        (out_dir / f"throttle_log_{run_id}.json").write_text(json.dumps(THROTTLE_LOG, indent=1), encoding="utf-8")
    print(f"Wrote collection report to {report_path}")
    if any(r.get("status") == "failed" for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
