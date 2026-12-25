"""End-to-end smoke test against a local mock server (no internet). Run: python tests/smoke_test.py"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys
import tempfile
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "scripts"
sys.path.insert(0, str(HERE))
import mock_server  # noqa: E402

results: list[tuple[str, bool, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))


def rows(path: Path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="hcc_test_"))
    proj = tmp / "proj"
    (proj / "scripts").mkdir(parents=True)
    (proj / "config").mkdir()
    for p in SRC.glob("*.py"):
        shutil.copy(p, proj / "scripts" / p.name)
    shutil.copy(HERE / "stub_common.py", proj / "scripts" / "common.py")   # TEST-ONLY stub

    srv, base = mock_server.start()
    os.environ.update({"WIKIMEDIA_API_URL": f"{base}/w/api.php", "OPENVERSE_API_URL": f"{base}/openverse/v1/images/",
                       "EUROPEANA_API_URL": f"{base}/europeana/search.json", "EUROPEANA_API_KEY": "test",
                       "HCC_REQUEST_DELAY": "0"})
    sys.path.insert(0, str(proj / "scripts"))
    import collect, collect_from_config, build_metadata, dedupe, validate_metadata, provenance_utils  # noqa: E402

    # local files for the CSV source
    (proj / "tests").mkdir()
    (proj / "tests" / "loc1.png").write_bytes(mock_server.image_for("loc1"))
    with (proj / "tests" / "manual.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_url", "image_path", "license", "rights_status", "title", "source_page"])
        w.writerow([f"{base}/img/csv1.png", "", "CC BY 4.0", "", "CSV one", f"{base}/csvpage"])
        w.writerow(["", "loc1.png", "", "permission-required", "Local one", "file://manual"])
        w.writerow([f"{base}/img/csv1.png", "", "CC BY 4.0", "", "CSV one again", f"{base}/csvpage2"])

    cfg = {"sources": [
        {"id": "wm_cat", "type": "wikimedia", "category": "Category:Test_cat", "subcategory_depth": 1, "limit": 0,
         "license": "varies; check per-image metadata", "region": "India", "art_form": "Rangoli"},
        {"id": "wm_limit", "type": "wikimedia", "category": "Test_cat", "limit": 4},
        {"id": "wm_search", "type": "wikimedia", "query": "kolam", "limit": 10},
        {"id": "gallery", "type": "html", "url": f"{base}/gallery?page=1", "limit": 0,
         "license": "All rights reserved (site terms)", "rights_status": "all-rights-reserved",
         "items": {"container": "div.item", "image": "img", "image_attr": "data-src", "title": ".name",
                   "artist": ".by", "link": "a.detail"},
         "pagination": {"next": "a.next", "max_pages": 5}},
        {"id": "legacy", "type": "html", "url": f"{base}/legacy", "limit": 0},
        {"id": "openverse", "type": "openverse", "query": "kolam", "limit": 10},
        {"id": "europeana", "type": "europeana", "query": "kolam", "limit": 10},
        {"id": "manual", "type": "csv", "input": "tests/manual.csv", "respect_robots": True},
    ]}
    import yaml
    (proj / "config" / "sources.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

    sys.argv = ["collect_from_config.py", "--config", "config/sources.yaml"]
    try:
        collect_from_config.main()
        code = 0
    except SystemExit as e:
        code = int(e.code or 0)
    check("collect_from_config exits 0 (no source failed)", code == 0, str(code))

    rep = {r["source"]: r for r in json.loads((proj / "reports" / "collection_run.json").read_text())}
    S = lambda k: rep[k]["stats"]  # noqa: E731
    check("wikimedia: follows continue token across 3+1 batches, sub-category included",
          S("wm_cat")["saved"] == 6 and S("wm_cat")["scopes"] == 2, json.dumps(S("wm_cat")))
    check("wikimedia: same-source duplicate counted, 404 counted, pdf+svg skipped",
          S("wm_cat")["duplicates"] == 1 and S("wm_cat")["failed"] == 1 and S("wm_cat")["skipped_nonraster"] == 2,
          json.dumps(S("wm_cat")))
    check("wikimedia: limit stops early and reports truncated_by_limit",
          S("wm_limit")["examined"] == 4 and S("wm_limit")["truncated_by_limit"] is True, json.dumps(S("wm_limit")))
    check("wikimedia: search mode works (same files as wm_cat -> sightings, not new files)",
          S("wm_search")["saved"] == 0 and S("wm_search")["sightings"] == 2, json.dumps(S("wm_search")))
    check("html items mode: 3 pages followed, per-item saves, robots-blocked + non-image logged",
          S("gallery")["pages_fetched"] == 3 and S("gallery")["saved"] + S("gallery")["sightings"] == 4
          and S("gallery")["failed"] == 2,
          json.dumps(S("gallery")))
    check("html legacy mode: junk filtered, tiny image rejected",
          S("legacy")["saved"] + S("legacy")["sightings"] == 1 and S("legacy")["skipped_junk_urls"] == 2
          and S("legacy")["failed"] == 1,
          json.dumps(S("legacy")))
    check("openverse ok", S("openverse")["saved"] == 2, json.dumps(S("openverse")))
    check("europeana: falls back from broken full-size URL to preview",
          S("europeana")["saved"] == 2 and S("europeana")["failed"] == 1, json.dumps(S("europeana")))
    check("csv: remote url + local image_path + duplicate row skipped on resume",
          S("manual")["saved"] == 2 and S("manual")["skipped_existing"] == 1, json.dumps(S("manual")))

    meta = proj / "metadata"
    fails = " | ".join(r["error"] for r in rows(meta / "collection_failures.csv"))
    check("failure log has robots / not-an-image / too-small / 404",
          all(k in fails for k in ("robots.txt disallows", "not an image", "too small", "404")), fails[:300])
    sight = rows(meta / "sightings.csv")
    master = rows(meta / "master_metadata.csv")
    files_by_id = {r["image_id"]: r["file_path"] for r in master}
    non_primary = [r for r in sight if r["match_type"] != "primary"]
    check("sightings: every stored file has a primary sighting",
          {r["canonical_image_id"] for r in sight if r["match_type"] == "primary"} == set(files_by_id), "")
    check("sightings: copies keep full metadata and point at the canonical file",
          len(non_primary) >= 5 and all(r["canonical_image_id"] in files_by_id and r["file_path"] == files_by_id[r["canonical_image_id"]]
                                        and r["source"] for r in non_primary), str(len(non_primary)))
    check("sightings: wm_search sightings matched by URL before download",
          {r["match_type"] for r in sight if r["source"] == "wm_search"} == {"url"}, "")
    check("no file stored twice (global SHA index)", len({r["sha256"] for r in master}) == len(master), "")
    check("new fields: license_family + flags + platform_id filled",
          all(r["license_family"] for r in master) and all(r["platform_id"].startswith("commons:") for r in master if r["source"] == "wm_cat")
          and {r["commercial_ok"] for r in master} <= {"yes", "no", "unknown"}, "")
    by = {}
    for r in sight:  # per-source checks use sightings (a source's copies live there)
        by.setdefault(r["source"], []).append(r)
    rs = lambda src: sorted(r["rights_status"] for r in by[src] if src != "wm_cat" or r["match_type"] == "primary")  # noqa: E731
    check("rights: per-image licence classified (BY-SA open, BY-NC restricted, none unknown, CC0 open)",
          rs("wm_cat").count("restricted") == 1 and rs("wm_cat").count("unknown") == 1 and rs("wm_cat").count("open") == 4,
          str(rs("wm_cat")))
    check("rights: YAML declaration wins when more restrictive (gallery)", set(rs("gallery")) == {"all-rights-reserved"}, str(rs("gallery")))
    check("rights: YAML placeholder licence is NOT stored", all("varies" not in r["license"] for r in by["wm_cat"]))
    check("rights: Europeana URLs parsed (NC-SA restricted, PD mark open)", rs("europeana") == ["open", "restricted"], str(rs("europeana")))
    check("rights: csv per-row declaration", "permission-required" in rs("manual"), str(rs("manual")))
    check("html: per-item title/artist/detail page recorded",
          {r["artist"] for r in by["gallery"]} == {"Alice", "Bob", "Cara", "Dan"} and all("/design/" in r["source_page"] for r in by["gallery"]))
    check("wikimedia: artist HTML stripped, description cleaned",
          all(r["artist"] == "Jane Doe" and r["description"] == "A kolam" for r in by["wm_cat"]))
    check("region/art_form propagated from YAML", all(r["region"] == "India" and r["art_form"] == "Rangoli" for r in by["wm_cat"]))

    # ---- header migration of an older master CSV
    old = tmp / "old.csv"
    old.write_text("image_id,source\nabc,x\n", encoding="utf-8")
    provenance_utils.append_row_ext(old, {"image_id": "def", "source": "y", "rights_status": "open"}, ["image_id", "source", "rights_status"])
    r_old = rows(old)
    check("append_row_ext migrates older header, keeps old rows", [r["image_id"] for r in r_old] == ["abc", "def"] and r_old[0]["rights_status"] == "")

    # ---- Kaggle with a faked client (no network / credentials)
    class FakeApi:
        def authenticate(self): pass
        def dataset_download_files(self, dataset, path, unzip=True, **kw):
            for cls, name in [("Animal", "k1"), ("Footprint", "k2")]:
                (Path(path) / cls).mkdir(parents=True, exist_ok=True)
                (Path(path) / cls / f"{name}.png").write_bytes(mock_server.image_for(name))
    for mod, attr in [("kaggle", None), ("kaggle.api", None), ("kaggle.api.kaggle_api_extended", FakeApi)]:
        m = types.ModuleType(mod)
        if attr:
            m.KaggleApi = attr
        sys.modules[mod] = m
    st = {}
    kr = collect.collect_kaggle("owner/slug", limit=0, source_name="kaggle_fake", license="CC BY 4.0", stats=st)
    ex = [json.loads(r["extra"]) for r in kr]
    check("kaggle: folder label kept, stable kaggle:// locator, YAML licence used",
          {e["folder_label"] for e in ex} == {"Animal", "Footprint"} and all(r["original_url"].startswith("kaggle://owner/slug/") for r in kr)
          and all(r["rights_status"] == "open" for r in kr), str(st))

    # ---- Hugging Face parquet with embedded images
    import pandas as pd
    pq = tmp / "train.parquet"
    pd.DataFrame({"image": [{"bytes": mock_server.image_for("h1"), "path": "h1.png"}, {"bytes": mock_server.image_for("h2"), "path": "h2.png"}],
                  "text": ["a symmetrical kolam", "a floral kolam"]}).to_parquet(pq)
    st = {}
    out: list = []
    d = collect.ensure_dirs()
    n = collect._hf_ingest_local_file(pq, "data/train.parquet", "owner/ds", "rev123", "https://huggingface.co/datasets/owner/ds",
                                      "hf_fake", d["raw"] / "hf_fake", d["metadata"], out, st, 0, "CC BY 4.0", "", "", "", "", "")
    check("huggingface parquet: embedded images extracted with captions + revision",
          n == 2 and st["saved"] == 2 and out[0]["description"] == "a symmetrical kolam" and "rev123" in out[0]["original_url"], str(st))

    # ---- build_metadata / validate / dedupe
    sys.argv = ["build_metadata.py"]
    build_metadata.main()
    master = rows(meta / "master_metadata.csv")
    sidecars = len([p for p in (proj / "data" / "raw").rglob("*.json")])
    check("build_metadata: one row per sidecar, rights_status + relevance columns present",
          len(master) == sidecars and "rights_status" in master[0] and "relevance" in master[0]
          and all(r["relevance"] == "unreviewed" for r in master), f"{len(master)} vs {sidecars}")
    man = rows(meta / "source_manifest.csv")
    check("source_manifest has rights_status", "rights_status" in man[0])

    sys.argv = ["validate_metadata.py", "--check-files"]
    try:
        validate_metadata.main()
        vcode = 0
    except SystemExit as e:
        vcode = int(e.code or 0)
    vrep = json.loads((proj / "reports" / "metadata_validation_report.json").read_text())
    blank_license = sum(1 for r in master if not r["license"].strip())
    check("validate_metadata: fails only on REQUIRED gaps (blank licence rows), not on missing artist/title",
          vcode == 1 and vrep["records_with_missing_required"] == blank_license and blank_license > 0, json.dumps(vrep)[:300])
    check("validate_metadata: recommended gaps are warnings", vrep["records_with_missing_recommended"] > 0)
    check("validate_metadata: same image from two sources is NOT a duplicate row", vrep["duplicate_source_image_id_rows"] == 0, json.dumps(vrep)[:200])
    # fill the blank licences -> validation must now pass (exit 0)
    mm = rows(meta / "master_metadata.csv")
    for r in mm:
        if not r["license"].strip():
            r["license"] = "CC BY 4.0"
    with (meta / "master_metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mm[0].keys())); w.writeheader(); w.writerows(mm)
    sys.argv = ["validate_metadata.py", "--check-files"]
    try:
        validate_metadata.main(); vcode2 = 0
    except SystemExit as e:
        vcode2 = int(e.code or 0)
    check("validate_metadata: passes (exit 0) once required fields are filled", vcode2 == 0, str(vcode2))
    sys.argv = ["validate_metadata.py", "--strict"]
    try:
        validate_metadata.main(); vcode3 = 0
    except SystemExit as e:
        vcode3 = int(e.code or 0)
    check("validate_metadata: --strict fails on recommended gaps", vcode3 == 1)
    check("validate_metadata: rights_status counts reported", "unknown" in vrep["rights_status_counts"])

    sys.argv = ["dedupe.py", "--raw-dir", "data/raw"]
    dedupe.main()
    cl = rows(meta / "image_clusters.csv")
    sha = lambda name: __import__("hashlib").sha256(mock_server.image_for(name)).hexdigest()  # noqa: E731
    cid = lambda name: {r["cluster_id"] for r in cl if r["sha256"] == sha(name)}  # noqa: E731
    check("dedupe: exact copies across sources stored once (sightings hold the other sources)",
          len(cid("a")) == 1 and len({r["image_path"] for r in cl if r["sha256"] == sha("a")}) == 1
          and len({r["source"] for r in rows(meta / "sightings.csv") if r["sha256"] == sha("a") or r["canonical_image_id"] == sha("a")[:16]}) >= 3)
    check("dedupe: rotated copy clustered with original", cid("a_rot") == cid("a"), f"{cid('a_rot')} vs {cid('a')}")
    check("dedupe: resized copy clustered with original", cid("b_big") == cid("b"))
    check("dedupe: unrelated patterns stay apart", len({next(iter(cid(x))) for x in ("a", "b", "c", "d")}) == 4)
    drep = json.loads((proj / "reports" / "dedupe_report.json").read_text())
    check("dedupe: nothing deleted, report has calibration histogram", "nn_histogram_phash_best_variant" in drep and len(list((proj / "data" / "raw").rglob("*.png"))) > 0)

    # ---- idempotent re-run: known (source, URL) pairs skipped, nothing new saved
    before = len(rows(meta / "master_metadata.csv"))
    sys.argv = ["collect_from_config.py", "--config", "config/sources.yaml", "--only", "wm_cat,gallery", "--force"]
    try:
        collect_from_config.main(); c2 = 0
    except SystemExit as e:
        c2 = int(e.code or 0)
    rep2 = {r["source"]: r for r in json.loads((proj / "reports" / "collection_run.json").read_text())}
    after = len(rows(meta / "master_metadata.csv"))
    check("re-run skips known source URLs (saved=0, no overwrite, metadata unchanged)",
          rep2["wm_cat"]["stats"]["saved"] == 0 and rep2["wm_cat"]["stats"]["skipped_existing"] == 7
          and rep2["wm_cat"]["stats"].get("sightings", 0) == 0
          and rep2["gallery"]["stats"]["saved"] == 0 and rep2["gallery"]["stats"]["skipped_existing"] == 4
          and after == before,
          json.dumps({k: v["stats"] for k, v in rep2.items()}))

    # ---- completed sources are skipped on the next run unless --force
    sys.argv = ["collect_from_config.py", "--config", "config/sources.yaml", "--only", "wm_cat"]
    try:
        collect_from_config.main()
    except SystemExit:
        pass
    rep3 = json.loads((proj / "reports" / "collection_run.json").read_text())
    check("source_status: complete source skipped without --force", rep3 == [], str(rep3)[:200])

    # ---- 429 + Retry-After is honoured and retried
    import time as _t
    sess = collect.load_session()
    t0 = _t.monotonic()
    r429 = provenance_utils.polite_get(sess, f"{base}/throttled.png", timeout=10)
    check("polite_get: 429 with Retry-After waits and retries", r429.status_code == 200 and _t.monotonic() - t0 >= 0.9,
          f"{r429.status_code}")

    # ---- exclude_terms: matching items logged with metadata, not downloaded
    collect.set_source_settings(exclude_terms=["pond"])
    st = {}
    rec = collect.base_record(source="ex", source_type="test", original_url=f"{base}/img/pondpic.png", title="Kolam pond in Bogor")
    res = collect.ingest(rec, d["raw"] / "ex", d["metadata"], sess, [], st)
    collect.set_source_settings()
    exc = rows(meta / "excluded_items.csv")
    check("exclude_terms: matched record excluded + logged", res == "excluded" and exc[-1]["excluded_by"] == "pond", res)

    # ---- build_metadata merges multi-valued fields across sightings
    sys.argv = ["build_metadata.py"]
    build_metadata.main()
    mm2 = {r["image_id"]: r for r in rows(meta / "master_metadata.csv")}
    multi = [r for r in mm2.values() if " | " in r.get("found_via_sources", "")]
    check("build_metadata: found_via_sources / search_terms merged across sightings", len(multi) >= 2,
          str([r.get("found_via_sources") for r in list(mm2.values())[:5]]))

    srv.shutdown()
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
    print("temp project:", proj)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
