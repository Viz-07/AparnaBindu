"""Download images from curated sources and write full provenance metadata.

Patched version. Main behavioural changes vs. the original:
  * one failing image no longer aborts a source (failures -> metadata/collection_failures.csv)
  * same-source duplicates keep their provenance (metadata/provenance_links.csv), originals are never overwritten
  * Wikimedia: follows the API `continue` token, optional sub-category recursion, skips non-raster files
  * HTML: per-item selectors, pagination, robots.txt, per-host delay, junk-image filter
  * licence / rights_status are propagated (per-image licence wins; YAML value is only a fallback)
  * Kaggle / Hugging Face: dataset provenance kept (folder labels, revision), parquet images supported
  * every collector reports stats (examined / saved / duplicates / failed / truncated_by_limit)
`limit` now means "max items examined per source"; 0 or negative = no cap.
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from common import (  # your existing helpers
    CollectorError,
    ensure_dirs,
    load_env,
    now_iso,
    read_csv_rows,
    safe_filename,
    save_json,
    session_with_retries,
    user_agent,
    validate_image,
)
from provenance_utils import (
    append_row_ext,
    is_placeholder_license,
    license_family,
    license_flags,
    log_failure,
    log_provenance_link,
    polite_get,
    resolve_rights,
    robots_allowed,
)
from corpus_index import get_index, normalize_url

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR_VERSION = "hcc-0.3.0"

META_FIELDS = [
    # identity / where it came from
    "image_id", "source", "source_type", "original_url", "download_url", "source_page", "platform_id",
    # rights
    "license", "license_url", "license_family", "commercial_ok", "derivatives_ok", "redistribution_ok",
    "rights_status", "rights_holder", "rights_evidence", "attribution", "artist",
    # who / when
    "uploader", "upload_date", "date_taken", "date",
    # descriptive text (raw, for term mining)
    "title", "description", "tags", "platform_tags", "commons_categories", "depicts",
    "search_term", "search_lang",
    # context declared per source
    "region", "art_form", "design_type", "shape",
    # dataset provenance
    "dataset_id", "dataset_version", "dataset_licence", "dataset_doi", "dataset_citation", "upstream_source",
    # flags / review
    "is_synthetic", "relevance", "label_hints",
    # file
    "download_date", "sha256", "file_sha256", "file_path", "width", "height", "original_width", "original_height",
    "format", "bytes", "phash", "exif_camera", "exif_datetime", "has_gps", "resized",
    # run
    "collection_run_id", "collector_version", "extra",
]

WIKIMEDIA_API = os.getenv("WIKIMEDIA_API_URL", "https://commons.wikimedia.org/w/api.php")
WIKIDATA_API = os.getenv("WIKIDATA_API_URL", "https://www.wikidata.org/w/api.php")
OPENVERSE_API = os.getenv("OPENVERSE_API_URL", "https://api.openverse.org/v1/images/")
EUROPEANA_API = os.getenv("EUROPEANA_API_URL", "https://api.europeana.eu/record/v2/search.json")
MAX_BYTES = int(os.getenv("HCC_MAX_BYTES", str(80 * 1024 * 1024)))
MAX_SIDE = int(os.getenv("HCC_MAX_SIDE", "2048"))           # stored longest side; 0 = keep original
COMMONS_THUMB_WIDTH = int(os.getenv("HCC_COMMONS_THUMB", "1920"))  # a standard Commons thumbnail step
MIN_FREE_GB = float(os.getenv("HCC_MIN_FREE_GB", "15"))
RASTER_MIMES = {"image/jpeg", "image/png", "image/webp", "image/gif", "image/tiff", "image/bmp"}
_JUNK_URL = re.compile(r"(logo|icon|sprite|avatar|favicon|banner|spinner|loading|placeholder|\.svg($|\?))", re.I)
LIST_SEP = " | "


class DuplicateImage(Exception):
    """Same bytes already stored (any source); a sighting row was written instead."""


class DiskFull(Exception):
    """Free disk space fell below HCC_MIN_FREE_GB; the whole run must stop."""


# --------------------------------------------------------------------------- small helpers
def load_session() -> requests.Session:
    load_env()
    return session_with_retries()


def hashlib_sha256(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def html_to_text(value: Any) -> str:
    if value is None:
        return ""
    return clean_text(re.sub(r"<[^>]+>", " ", str(value)))


def join_list(values: Any) -> str:
    if values is None:
        return ""
    if isinstance(values, str):
        return clean_text(values)
    out, seen = [], set()
    for v in values:
        v = clean_text(v)
        if v and v.lower() not in seen:
            seen.add(v.lower())
            out.append(v)
    return LIST_SEP.join(out)


_SCRIPTS = [
    ("ta", 0x0B80, 0x0BFF), ("te", 0x0C00, 0x0C7F), ("kn", 0x0C80, 0x0CFF), ("ml", 0x0D00, 0x0D7F),
    ("bn", 0x0980, 0x09FF), ("hi/mr", 0x0900, 0x097F), ("gu", 0x0A80, 0x0AFF), ("pa", 0x0A00, 0x0A7F),
    ("or", 0x0B00, 0x0B7F),
]


def script_lang(text: str) -> str:
    for ch in text or "":
        o = ord(ch)
        for lang, lo, hi in _SCRIPTS:
            if lo <= o <= hi:
                return lang
    return "en" if text else ""


def pick_license(per_item: Any, default: str = "") -> str:
    """Per-image licence wins; the YAML value is only a fallback, placeholders are never stored."""
    per_item = clean_text(per_item)
    if per_item and not is_placeholder_license(per_item):
        return per_item
    return default if default and not is_placeholder_license(default) else ""


def _ext_for(url: str, content_type: str = "") -> str:
    ext = Path(urlparse(url).path).suffix.lower()
    if not ext or len(ext) > 6:
        ext = mimetypes.guess_extension((content_type or "").split(";")[0].strip()) or ".bin"
    return {".jpeg": ".jpg", ".jpe": ".jpg", ".tif": ".tiff"}.get(ext, ext)


def _ext_from_bytes(raw: bytes) -> str:
    from PIL import Image

    try:
        fmt = (Image.open(io.BytesIO(raw)).format or "").lower()
    except Exception:
        return ".bin"
    return {"jpeg": ".jpg", "tiff": ".tiff"}.get(fmt, f".{fmt}" if fmt else ".bin")


def _bump(stats: Dict[str, Any], key: str, n: int = 1) -> None:
    stats[key] = stats.get(key, 0) + n


def _finalize(stats: Dict[str, Any]) -> Dict[str, Any]:
    for k in ("examined", "saved", "duplicates", "sightings", "failed"):
        stats.setdefault(k, 0)
    stats.setdefault("truncated_by_limit", False)
    return stats


def is_url_seen(meta_dir: Path, url: str, source: str = "") -> bool:
    """(source, url) already recorded in an earlier run (master or sightings) -> skip silently."""
    return bool(url) and (source, normalize_url(url)) in get_index(meta_dir).source_urls


def base_record(
    source: str,
    source_type: str,
    original_url: str,
    source_page: str = "",
    license: str = "",
    attribution: str = "",
    artist: str = "",
    title: str = "",
    description: str = "",
    date: str = "",
    region: str = "",
    art_form: str = "",
    design_type: str = "",
    shape: str = "",
    tags: str = "",
    extra: Optional[Dict[str, Any]] = None,
    rights_status: str = "",
    **fields: Any,
) -> Dict[str, Any]:
    """One sighting's metadata. Extra keyword fields must be names in META_FIELDS (lists are joined)."""
    lic_url = clean_text(fields.pop("license_url", ""))
    fam = license_family(license, lic_url)
    rec: Dict[str, Any] = {k: "" for k in META_FIELDS}
    rec.update({
        "source": source,
        "source_type": source_type,
        "original_url": original_url,
        "source_page": source_page,
        "license": license,
        "license_url": lic_url,
        "license_family": fam,
        "rights_status": resolve_rights(license, rights_status),
        "attribution": attribution,
        "artist": artist,
        "title": title,
        "description": description,
        "date": date,
        "region": region,
        "art_form": art_form,
        "design_type": design_type,
        "shape": shape,
        "tags": join_list(tags),
        "relevance": "unreviewed",
        "collection_run_id": os.getenv("HCC_RUN_ID", ""),
        "collector_version": COLLECTOR_VERSION,
        "extra": json.dumps(extra or {}, ensure_ascii=False),
    })
    rec.update(license_flags(fam))
    for k, v in fields.items():
        if k not in rec:
            raise KeyError(f"unknown metadata field {k}")
        rec[k] = join_list(v) if isinstance(v, (list, tuple, set)) else ("" if v is None else v)
    if rec.get("search_term") and not rec.get("search_lang"):
        rec["search_lang"] = script_lang(rec["search_term"])
    if rec.get("is_synthetic") in (True, False):
        rec["is_synthetic"] = "true" if rec["is_synthetic"] else "false"
    return rec


# --------------------------------------------------------------------------- storing
_SAVES_SINCE_DISK_CHECK = [0]


def _check_disk() -> None:
    _SAVES_SINCE_DISK_CHECK[0] += 1
    if _SAVES_SINCE_DISK_CHECK[0] % 50 != 1:
        return
    free_gb = shutil.disk_usage(ROOT).free / 1e9
    if free_gb < MIN_FREE_GB:
        raise DiskFull(f"only {free_gb:.1f} GB free (< {MIN_FREE_GB} GB)")


def _file_facts(im) -> Dict[str, Any]:
    """EXIF camera/datetime and a coarse has_gps flag (no coordinates are stored)."""
    facts = {"exif_camera": "", "exif_datetime": "", "has_gps": ""}
    try:
        ex = im.getexif()
        if ex:
            make, model = clean_text(ex.get(271, "")), clean_text(ex.get(272, ""))
            facts["exif_camera"] = clean_text(f"{make} {model}")
            facts["exif_datetime"] = clean_text(ex.get(306, ""))
            try:
                sub = ex.get_ifd(0x8769)
                facts["exif_datetime"] = clean_text(sub.get(36867, "")) or facts["exif_datetime"]
            except Exception:
                pass
            facts["has_gps"] = "true" if 34853 in ex else "false"
    except Exception:
        pass
    return facts


def _phash_hex(path: Path) -> str:
    try:
        import dedupe  # same folder; reuse its DCT pHash (identity orientation)

        p, _a = dedupe.hashes(dedupe.load_gray(path))
        return f"{int(p[0]):016x}"
    except Exception:
        return ""


def _prepare_bytes(raw: bytes, ext: str, min_side: int) -> Tuple[bytes, str, Dict[str, Any]]:
    """Decode, check size, downscale to MAX_SIDE if needed. Returns (bytes_to_store, ext, facts)."""
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
    except Exception as e:
        raise CollectorError(f"undecodable image: {e}") from e
    w, h = im.size
    if min_side and min(w, h) < min_side:
        raise CollectorError(f"too small: {w}x{h} (< {min_side}px)")
    facts = _file_facts(im)
    facts.update({"original_width": w, "original_height": h, "resized": "false"})
    fmt = (im.format or "").upper()
    if MAX_SIDE and max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / float(max(w, h))
        has_alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        im2 = im.convert("RGBA" if has_alpha else "RGB")
        im2 = im2.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        if im2.mode == "RGBA":
            im2.save(buf, format="PNG", optimize=True)
            ext = ".png"
        else:
            im2.save(buf, format="JPEG", quality=92, optimize=True)
            ext = ".jpg"
        facts["resized"] = "true"
        return buf.getvalue(), ext, facts
    if fmt == "JPEG":
        ext = ".jpg"
    elif fmt and (not ext or ext == ".bin"):
        ext = _ext_from_bytes(raw)
    return raw, ext, facts


def store_image(rec: Dict[str, Any], raw: bytes, ext: str, raw_dir: Path, meta_dir: Path,
                min_side: int = 0) -> Dict[str, Any]:
    """Content-addressed store with a GLOBAL SHA-256 check.

    image_id / sha256 come from the downloaded bytes (the dedup key). If those bytes are already stored
    (from any source), only a sighting row is written and DuplicateImage is raised.
    """
    if not raw:
        raise CollectorError("Empty image data")
    if len(raw) > MAX_BYTES:
        raise CollectorError(f"File too large: {len(raw)} bytes")
    idx = get_index(meta_dir)
    h = hashlib_sha256(raw)
    hit = idx.match_sha(h)
    if hit:
        idx.add_sighting(dict(rec, file_path=hit[1], sha256=h), hit[0], "sha256", META_FIELDS)
        raise DuplicateImage(hit[1])
    _check_disk()
    data, ext, facts = _prepare_bytes(raw, (ext or "").lower(), min_side)
    image_id = h[:16]
    if not ext or len(ext) > 6:
        ext = ".bin"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"{image_id}{ext}"
    tmp = out_path.with_suffix(out_path.suffix + ".part")
    tmp.write_bytes(data)
    try:
        width, height, fmt = validate_image(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out_path)

    rec = dict(rec)
    rec.update(facts)
    rec.update({
        "image_id": image_id,
        "download_date": now_iso(),
        "sha256": h,
        "file_sha256": hashlib_sha256(data) if data is not raw else h,
        "file_path": str(out_path.relative_to(ROOT)),
        "width": width,
        "height": height,
        "format": fmt,
        "bytes": len(data),
        "phash": _phash_hex(out_path),
    })
    save_json(out_path.with_suffix(".json"), rec)
    append_row_ext(meta_dir / "master_metadata.csv", rec, META_FIELDS)
    idx.register_file(rec)
    idx.add_sighting(rec, image_id, "primary", META_FIELDS)
    return rec


def save_record(rec: Dict[str, Any], raw_dir: Path, meta_dir: Path, session: requests.Session,
                timeout: float = 60.0, check_robots: bool = False, min_side: int = 0) -> Dict[str, Any]:
    url = rec.get("download_url") or rec.get("original_url") or ""
    if not url:
        raise CollectorError("Missing original_url")
    if check_robots and not robots_allowed(session, url, user_agent()):
        raise CollectorError(f"robots.txt disallows {url}")
    resp = polite_get(session, url, headers={"User-Agent": user_agent()}, timeout=timeout,
                      stream=True, allow_redirects=True)
    try:
        resp.raise_for_status()
        ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype and not (ctype.startswith("image/") or ctype in ("application/octet-stream", "binary/octet-stream")):
            raise CollectorError(f"not an image (Content-Type {ctype})")
        clen = resp.headers.get("Content-Length")
        if clen and clen.isdigit() and int(clen) > MAX_BYTES:
            raise CollectorError(f"File too large: {clen} bytes")
        raw = resp.content
    finally:
        resp.close()
    if not rec.get("download_url"):
        rec = dict(rec, download_url=url)
    return store_image(rec, raw, _ext_for(url, ctype), raw_dir, meta_dir, min_side=min_side)


# Per-source settings applied to every record of the source currently running (set by collect_from_config):
#   fields        - metadata defaults, e.g. {"is_synthetic": "true"}
#   exclude_terms - lower-case terms; a record whose title/description/tags/categories contain one is NOT
#                   downloaded but logged with full metadata in metadata/excluded_items.csv
SOURCE_SETTINGS: Dict[str, Any] = {"fields": {}, "exclude_terms": []}
_SYNTH_PATH = re.compile(r"(generated|synthetic|lora|stable.?diffusion|diffusion|gan[_/-]|_gan\b|dall-?e|midjourney|"
                         r"text.?to.?image|sdxl|output[s]?/)", re.I)


def set_source_settings(fields: Optional[Dict[str, Any]] = None, exclude_terms: Optional[List[str]] = None) -> None:
    SOURCE_SETTINGS["fields"] = dict(fields or {})
    SOURCE_SETTINGS["exclude_terms"] = [t.lower() for t in (exclude_terms or []) if t]


def _apply_source_settings(rec: Dict[str, Any], meta_dir: Path, stats: Dict[str, Any]) -> bool:
    """Fill defaults; return False (and log) if the record matches an exclude term."""
    for k, v in SOURCE_SETTINGS["fields"].items():
        if k in rec and rec.get(k) in ("", None):
            rec[k] = "true" if v is True else ("false" if v is False else v)
    if not rec.get("is_synthetic") and rec.get("source_type") in ("kaggle", "huggingface", "zenodo", "manual_csv") \
            and _SYNTH_PATH.search(f"{rec.get('original_url', '')} {rec.get('tags', '')}"):
        rec["is_synthetic"] = "likely"   # path/folder says generated; verify by eye
    terms = SOURCE_SETTINGS["exclude_terms"]
    if terms:
        hay = " ".join(str(rec.get(k, "")) for k in ("title", "description", "tags", "platform_tags",
                                                         "commons_categories", "depicts")).lower()
        hit = next((t for t in terms if re.search(r"(?<!\w)" + re.escape(t) + r"(?!\w)", hay)), None)
        if hit:
            row = dict(rec, excluded_by=hit, excluded_time=now_iso())
            append_row_ext(meta_dir / "excluded_items.csv", row, ["excluded_by", "excluded_time"] + META_FIELDS)
            _bump(stats, "excluded")
            return False
    return True


def ingest(rec: Dict[str, Any], raw_dir: Path, meta_dir: Path, session: requests.Session,
           out: List[Dict[str, Any]], stats: Dict[str, Any], **kw) -> str:
    """Download one record; never raises for per-image problems (DiskFull does propagate).

    1. already recorded for this source in an earlier run -> skip (no HTTP)
    2. same platform id / URL already stored from another source -> sighting row only (no HTTP)
    3. download; same bytes already stored -> sighting row only
    """
    idx = get_index(meta_dir)
    if idx.already_recorded(rec):
        _bump(stats, "skipped_existing")
        return "skipped"
    if not _apply_source_settings(rec, meta_dir, stats):
        return "excluded"
    hit = idx.match_before_download(rec)
    if hit:
        idx.add_sighting(rec, hit[0], hit[1], META_FIELDS)
        _bump(stats, "sightings")
        return "sighting"
    try:
        saved = save_record(rec, raw_dir, meta_dir, session, **kw)
    except DuplicateImage:
        _bump(stats, "duplicates")
        return "duplicate"
    except DiskFull:
        raise
    except Exception as e:  # noqa: BLE001 - per-image failure must not stop the source
        log_failure(meta_dir, rec, f"{type(e).__name__}: {e}")
        _bump(stats, "failed")
        return "failed"
    out.append(saved)
    _bump(stats, "saved")
    return "saved"


def ingest_bytes(rec: Dict[str, Any], raw: bytes, ext: str, raw_dir: Path, meta_dir: Path,
                 out: List[Dict[str, Any]], stats: Dict[str, Any], min_side: int = 0) -> str:
    idx = get_index(meta_dir)
    if idx.already_recorded(rec):
        _bump(stats, "skipped_existing")
        return "skipped"
    if not _apply_source_settings(rec, meta_dir, stats):
        return "excluded"
    try:
        saved = store_image(rec, raw, ext, raw_dir, meta_dir, min_side=min_side)
    except DuplicateImage:
        _bump(stats, "duplicates")
        return "duplicate"
    except DiskFull:
        raise
    except Exception as e:  # noqa: BLE001
        log_failure(meta_dir, rec, f"{type(e).__name__}: {e}")
        _bump(stats, "failed")
        return "failed"
    out.append(saved)
    _bump(stats, "saved")
    return "saved"


def _limit_reached(limit: int, examined: int) -> bool:
    return limit > 0 and examined >= limit


# --------------------------------------------------------------------------- Wikimedia Commons
def _wm_get(session: requests.Session, params: Dict[str, Any]) -> Dict[str, Any]:
    r = polite_get(session, WIKIMEDIA_API, params=params, headers={"User-Agent": user_agent()}, timeout=30)
    r.raise_for_status()
    return r.json()


def _strip_category_prefix(name: str) -> str:
    name = (name or "").strip()
    return name.split(":", 1)[1] if name.lower().startswith("category:") else name


def _wikimedia_scopes(session: requests.Session, category: str, depth: int,
                      max_categories: int = 300) -> List[Tuple[str, int]]:
    """Category plus sub-categories down to `depth` (breadth-first, cycle-safe, capped)."""
    scopes: List[Tuple[str, int]] = [(category, 0)]
    seen = {category.replace("_", " ")}
    frontier = [category]
    for d in range(max(0, int(depth))):
        nxt: List[str] = []
        for cat in frontier:
            cont: Dict[str, Any] = {}
            while True:
                data = _wm_get(session, {"action": "query", "format": "json", "list": "categorymembers",
                                         "cmtitle": f"Category:{cat}", "cmtype": "subcat", "cmlimit": 500, **cont})
                for m in data.get("query", {}).get("categorymembers", []):
                    name = _strip_category_prefix(m.get("title", ""))
                    key = name.replace("_", " ")
                    if name and key not in seen and len(seen) < max_categories:
                        seen.add(key)
                        nxt.append(name)
                        scopes.append((name, d + 1))
                if "continue" in data:
                    cont = data["continue"]
                else:
                    break
        frontier = nxt
    return scopes


WIKIDATA_LANGS = "en|ta|te|kn|ml|hi|mr|bn|gu|pa|or"
_WD_LABELS: Dict[str, Dict[str, str]] = {}


def _wd_cache_path() -> Path:
    return ROOT / "metadata" / "wikidata_labels_cache.json"


def _wd_labels(session: requests.Session, qids: List[str]) -> Dict[str, Dict[str, str]]:
    """Q-id -> {lang: label}; cached on disk across runs."""
    if not _WD_LABELS and _wd_cache_path().exists():
        try:
            _WD_LABELS.update(json.loads(_wd_cache_path().read_text(encoding="utf-8")))
        except Exception:
            pass
    todo = [q for q in dict.fromkeys(qids) if q and q not in _WD_LABELS]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        try:
            r = polite_get(session, WIKIDATA_API, params={"action": "wbgetentities", "ids": "|".join(chunk),
                                                          "props": "labels", "languages": WIKIDATA_LANGS,
                                                          "format": "json"},
                           headers={"User-Agent": user_agent()}, timeout=30)
            r.raise_for_status()
            for q, ent in (r.json().get("entities") or {}).items():
                _WD_LABELS[q] = {lang: v.get("value", "") for lang, v in (ent.get("labels") or {}).items()}
        except Exception:
            for q in chunk:
                _WD_LABELS.setdefault(q, {})
    if todo:
        try:
            _wd_cache_path().parent.mkdir(parents=True, exist_ok=True)
            _wd_cache_path().write_text(json.dumps(_WD_LABELS, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return {q: _WD_LABELS.get(q, {}) for q in qids}


def _commons_depicts(session: requests.Session, pageids: List[int]) -> Dict[int, List[Dict[str, Any]]]:
    """Structured-data 'depicts' (P180) per file: [{qid, labels{lang: label}}]."""
    out: Dict[int, List[str]] = {}
    for i in range(0, len(pageids), 50):
        chunk = pageids[i:i + 50]
        try:
            data = _wm_get(session, {"action": "wbgetentities", "format": "json",
                                     "ids": "|".join(f"M{p}" for p in chunk)})
        except Exception:
            continue
        for mid, ent in (data.get("entities") or {}).items():
            if not mid.startswith("M"):
                continue
            stmts = ent.get("statements") or ent.get("claims") or {}
            qids = []
            for st in stmts.get("P180", []) if isinstance(stmts, dict) else []:
                v = ((st.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
                if isinstance(v, dict) and v.get("id"):
                    qids.append(v["id"])
            if qids:
                out[int(mid[1:])] = qids
    all_q = [q for qs in out.values() for q in qs]
    labels = _wd_labels(session, all_q) if all_q else {}
    return {pid: [{"qid": q, "labels": labels.get(q, {})} for q in qs] for pid, qs in out.items()}


def collect_wikimedia(
    session: requests.Session,
    query: str = "",
    category: str = "",
    limit: int = 100,
    source_name: str = "wikimedia_commons",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    subcategory_depth: int = 0,
    max_categories: int = 300,
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if not query and not category:
        raise CollectorError("wikimedia needs --query or --category")
    stats = stats if stats is not None else {}
    limit = int(limit)
    category = _strip_category_prefix(category)
    dirs = ensure_dirs()
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    default_license = pick_license("", license)
    scopes = _wikimedia_scopes(session, category, subcategory_depth, max_categories) if category else [("", 0)]
    stats["scope_names"] = [s for s, _ in scopes][:500]
    out: List[Dict[str, Any]] = []
    seen_pageids = set()
    examined = 0
    more_available = False

    for si, (scope, depth) in enumerate(scopes):
        params: Dict[str, Any] = {
            "action": "query", "format": "json", "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata|sha1|timestamp|user",
            "iiurlwidth": COMMONS_THUMB_WIDTH,
        }
        if category:
            params.update({"generator": "categorymembers", "gcmtitle": f"Category:{scope}",
                           "gcmtype": "file", "gcmlimit": 50})
        else:
            params.update({"generator": "search", "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": 50})
        cont: Dict[str, Any] = {}
        stop = False
        while not stop:
            data = _wm_get(session, {**params, **cont})
            pages = data.get("query", {}).get("pages", {})
            batch: List[Tuple[int, Dict[str, Any], Dict[str, Any]]] = []
            for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
                pid = page.get("pageid")
                info_list = page.get("imageinfo", [])
                if not info_list or pid in seen_pageids:
                    continue
                seen_pageids.add(pid)
                info = info_list[0]
                if info.get("mime", "") not in RASTER_MIMES:
                    _bump(stats, "skipped_nonraster")
                    continue
                batch.append((pid, page, info))
            # depicts (P180) for the whole batch in 1-2 requests
            fresh = [pid for pid, _p, info in batch
                     if not is_url_seen(meta_dir, clean_text(info.get("url", "")), source_name)]
            depicts = _commons_depicts(session, fresh) if fresh else {}
            for pid, page, info in batch:
                if _limit_reached(limit, examined):
                    more_available = True
                    stop = True
                    break
                original_url = clean_text(info.get("url", ""))
                if not original_url:
                    continue
                if is_url_seen(meta_dir, original_url, source_name):
                    _bump(stats, "skipped_existing")
                    continue
                extmeta = info.get("extmetadata", {})

                def ev(key: str) -> str:
                    return extmeta.get(key, {}).get("value", "")

                license_ = clean_text(ev("LicenseShortName")) or clean_text(ev("UsageTerms")) or clean_text(ev("LicenseUrl"))
                artist = html_to_text(ev("Artist"))
                credit = html_to_text(ev("Credit"))
                dep = depicts.get(pid, [])
                dep_labels = [lab for d in dep for lab in d["labels"].values()]
                thumb = clean_text(info.get("thumburl", ""))
                rec = base_record(
                    source=source_name, source_type="wikimedia", original_url=original_url,
                    source_page=clean_text(info.get("descriptionurl", "")),
                    license=pick_license(license_, default_license),
                    license_url=clean_text(ev("LicenseUrl")),
                    rights_evidence="commons_extmetadata" if license_ else ("source_config" if default_license else "none"),
                    rights_holder=html_to_text(ev("Attribution")) or artist,
                    attribution=html_to_text(ev("Attribution")) or artist or credit, artist=artist,
                    title=clean_text(page.get("title", "")).replace("File:", ""),
                    description=html_to_text(ev("ImageDescription")),
                    date=clean_text(html_to_text(ev("DateTimeOriginal"))),
                    date_taken=clean_text(html_to_text(ev("DateTimeOriginal"))),
                    uploader=clean_text(info.get("user", "")), upload_date=clean_text(info.get("timestamp", "")),
                    download_url=thumb if thumb and int(info.get("width") or 0) > COMMONS_THUMB_WIDTH else original_url,
                    platform_id=f"commons:{pid}",
                    commons_categories=[c for c in clean_text(ev("Categories")).split("|") if c],
                    depicts=dep_labels,
                    search_term=f"Category:{scope}" if category else query,
                    search_lang=script_lang(scope if category else query),
                    original_width=info.get("width") or "", original_height=info.get("height") or "",
                    region=region, art_form=art_form, design_type=design_type, shape=shape,
                    rights_status=rights_status,
                    extra={"credit": credit, "mime_type": info.get("mime", ""), "sha1": info.get("sha1", ""),
                           "wikimedia_pageid": pid, "commons_category": scope, "category_depth": depth,
                           "query": query, "object_name": html_to_text(ev("ObjectName")),
                           "restrictions": html_to_text(ev("Restrictions")),
                           "copyrighted": clean_text(ev("Copyrighted")),
                           "attribution_required": clean_text(ev("AttributionRequired")),
                           "depicts_qids": [d["qid"] for d in dep], "depicts_full": dep},
                )
                examined += 1
                ingest(rec, raw_dir, meta_dir, session, out, stats)
            if stop:
                break
            if "continue" in data:
                if _limit_reached(limit, examined):
                    more_available = True
                    break
                cont = data["continue"]
            else:
                break
        if _limit_reached(limit, examined):
            if si < len(scopes) - 1:
                more_available = True
            break
    stats["examined"] = examined
    stats["scopes"] = len(scopes)
    stats["truncated_by_limit"] = more_available
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Openverse
def _checkpoint_path(source_name: str) -> Path:
    return ROOT / "reports" / "checkpoints" / f"{safe_filename(source_name)}.json"


def load_checkpoint(source_name: str) -> Dict[str, Any]:
    p = _checkpoint_path(source_name)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def save_checkpoint(source_name: str, data: Dict[str, Any]) -> None:
    p = _checkpoint_path(source_name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(data, time=now_iso()), indent=2), encoding="utf-8")


def collect_openverse(
    session: requests.Session,
    query: str,
    limit: int = 100,
    source_name: str = "openverse",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """All licences Openverse indexes (no license_type filter); every item's licence is recorded.

    Anonymous clients get shallow paging and a small daily request budget, so the last finished page is
    checkpointed and a throttled run resumes from there next time.
    """
    if not query:
        raise CollectorError("openverse needs --query")
    stats = stats if stats is not None else {}
    limit = int(limit)
    headers = {"User-Agent": user_agent()}
    token = os.getenv("OPENVERSE_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    dirs = ensure_dirs()
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    out: List[Dict[str, Any]] = []
    examined = 0
    ck = load_checkpoint(source_name)
    if ck.get("complete"):
        stats["stopped_reason"] = "checkpoint says complete"
        _finalize(stats)
        return out
    page = int(ck.get("next_page", 1))
    more = False
    while True:
        size = 20 if limit <= 0 else max(1, min(20, limit - examined))
        params = {"q": query, "page_size": size, "page": page, "mature": "false"}
        r = polite_get(session, OPENVERSE_API, params=params, headers=headers, timeout=30)
        if r.status_code in (401, 403, 429) or (r.status_code == 400 and page > 1):
            stats["stopped_reason"] = f"HTTP {r.status_code} on page {page}: {r.text[:200]}"
            save_checkpoint(source_name, {"next_page": page, "complete": r.status_code == 400})
            break
        try:
            r.raise_for_status()
            data = r.json()
        except Exception as e:  # noqa: BLE001
            stats["stopped_reason"] = f"error on page {page}: {e}"
            save_checkpoint(source_name, {"next_page": page})
            break
        items = data.get("results", [])
        if not items:
            save_checkpoint(source_name, {"next_page": page, "complete": True})
            break
        for item in items:
            if _limit_reached(limit, examined):
                more = True
                break
            url = item.get("url") or ""
            if not url:
                continue
            if is_url_seen(meta_dir, url, source_name):
                _bump(stats, "skipped_existing")
                continue
            lic = " ".join(str(x) for x in [item.get("license", ""), item.get("license_version", "")] if x)
            tag_names = [t.get("name", "") for t in (item.get("tags") or []) if isinstance(t, dict)]
            rec = base_record(
                source=source_name, source_type="openverse", original_url=url,
                source_page=item.get("foreign_landing_url", ""),
                license=pick_license(lic, license), license_url=item.get("license_url", ""),
                rights_evidence="openverse_api" if lic else "none",
                attribution=item.get("attribution", "") or item.get("creator", ""),
                artist=item.get("creator", ""), rights_holder=item.get("creator", ""),
                uploader=item.get("creator", ""),
                title=item.get("title", ""), description=item.get("description", "") or "",
                platform_id=f"openverse:{item.get('id', '')}", platform_tags=tag_names,
                upstream_source=f"{item.get('provider', '')}/{item.get('source', '')}",
                search_term=query, original_width=item.get("width") or "", original_height=item.get("height") or "",
                region=region, art_form=art_form, design_type=design_type, shape=shape,
                rights_status=rights_status,
                extra={"openverse_id": item.get("id", ""), "provider": item.get("provider", ""),
                       "foreign_landing_url": item.get("foreign_landing_url", ""),
                       "creator_url": item.get("creator_url", ""), "filetype": item.get("filetype", ""),
                       "category": item.get("category", ""), "tags_full": item.get("tags", []),
                       "source": item.get("source", ""), "indexed_on": item.get("indexed_on", "")},
            )
            examined += 1
            ingest(rec, raw_dir, meta_dir, session, out, stats)
        save_checkpoint(source_name, {"next_page": page + 1})
        if more or _limit_reached(limit, examined):
            break
        total_pages = data.get("page_count")
        if total_pages and page >= int(total_pages):
            save_checkpoint(source_name, {"next_page": page + 1, "complete": True})
            break
        page += 1
    stats["examined"] = examined
    stats["last_page"] = page
    stats["truncated_by_limit"] = more
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Europeana
def collect_europeana(
    session: requests.Session,
    query: str,
    limit: int = 100,
    source_name: str = "europeana",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if not query:
        raise CollectorError("europeana needs --query")
    api_key = os.getenv("EUROPEANA_API_KEY")
    if not api_key:
        raise CollectorError("EUROPEANA_API_KEY missing")
    stats = stats if stats is not None else {}
    limit = int(limit)
    dirs = ensure_dirs()
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    out: List[Dict[str, Any]] = []

    def first(v: Any) -> str:
        if isinstance(v, list):
            return clean_text(v[0]) if v else ""
        return clean_text(v)

    def lang_aware(v: Any) -> List[str]:
        vals: List[str] = []
        if isinstance(v, dict):
            for lst in v.values():
                vals.extend(lst if isinstance(lst, list) else [lst])
        elif isinstance(v, list):
            vals.extend(v)
        return [clean_text(x) for x in vals if clean_text(x) and not str(x).startswith("http")]

    examined = 0
    cursor = "*"
    more = False
    while True:
        rows = 100 if limit <= 0 else max(1, min(100, limit - examined))
        params = {"wskey": api_key, "query": query, "rows": rows, "profile": "rich",
                  "media": "true", "cursor": cursor, "qf": "TYPE:IMAGE"}
        r = polite_get(session, EUROPEANA_API, params=params, headers={"User-Agent": user_agent()}, timeout=30)
        r.raise_for_status()
        data = r.json()
        stats["total_results"] = data.get("totalResults", stats.get("total_results"))
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            if _limit_reached(limit, examined):
                more = True
                break
            shown_by = first(item.get("edmIsShownBy", []))
            preview = first(item.get("edmPreview", []))
            candidates = [u for u in dict.fromkeys([shown_by, preview]) if u]
            if not candidates:
                continue
            guid = first(item.get("guid", [])) or first(item.get("id", []))
            creator = first(item.get("dcCreator", []))
            rights = first(item.get("rights", []))
            data_provider = first(item.get("dataProvider", []))
            subjects = (lang_aware(item.get("dcSubjectLangAware")) + lang_aware(item.get("edmConceptPrefLabelLangAware"))
                        + lang_aware(item.get("dcTypeLangAware")) + lang_aware(item.get("edmPlaceLabelLangAware")))
            attempted = False
            for cand in candidates:
                if is_url_seen(meta_dir, cand, source_name):
                    _bump(stats, "skipped_existing")
                    attempted = True
                    break
                rec = base_record(
                    source=source_name, source_type="europeana", original_url=cand,
                    source_page=first(item.get("edmIsShownAt", [])) or guid,
                    license=pick_license(rights, license), license_url=rights if rights.startswith("http") else "",
                    rights_evidence="europeana_edm_rights" if rights else "none",
                    attribution=creator or data_provider, artist=creator, rights_holder=data_provider,
                    title=first(item.get("title", [])), description=first(item.get("dcDescription", [])),
                    date=first(item.get("year", [])) or first(item.get("edmTimespanLabel", [])),
                    platform_id=f"europeana:{first(item.get('id', []))}" if cand == shown_by else "",
                    platform_tags=subjects, upstream_source=f"{data_provider} / {first(item.get('provider', []))}",
                    search_term=query,
                    region=region, art_form=art_form, design_type=design_type, shape=shape,
                    rights_status=rights_status,
                    extra={"europeana_id": first(item.get("id", [])), "dataProvider": data_provider,
                           "provider": first(item.get("provider", [])),
                           "country": first(item.get("country", [])), "language": first(item.get("language", [])),
                           "type": first(item.get("type", [])), "year": item.get("year", []),
                           "guid": guid, "image_variant": "full" if cand == shown_by else "preview_thumbnail"},
                )
                attempted = True
                if ingest(rec, raw_dir, meta_dir, session, out, stats) != "failed":
                    break
            if attempted:
                examined += 1
        cursor = data.get("nextCursor")
        if more or not cursor or _limit_reached(limit, examined):
            break
    stats["examined"] = examined
    stats["truncated_by_limit"] = more
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- generic HTML
def _img_src(node, attr: str = "") -> str:
    if node is None:
        return ""
    attrs = [attr] if attr else ["data-src", "data-original", "data-lazy-src", "src"]
    for a in attrs:
        v = (node.get(a) or "").strip()
        if v and not v.startswith("data:"):
            return v
    return ""


def collect_html(
    session: requests.Session,
    url: str,
    limit: int = 100,
    source_name: str = "",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    selectors: Optional[Dict[str, str]] = None,
    license: str = "",
    rights_status: str = "",
    items: Optional[Dict[str, str]] = None,
    pagination: Optional[Dict[str, Any]] = None,
    min_side: int = 64,
    respect_robots: bool = True,
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    pagination = pagination or {}
    if not url and not pagination.get("urls"):
        raise CollectorError("html needs --url")
    stats = stats if stats is not None else {}
    limit = int(limit)
    selectors = selectors or {}
    items_cfg = items or {}
    max_pages = max(1, int(pagination.get("max_pages", 1)))
    next_sel = pagination.get("next", "")
    dirs = ensure_dirs()
    source_name = source_name or safe_filename(urlparse(url or pagination["urls"][0]).netloc)
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    default_license = pick_license("", license)
    ua = user_agent()

    queue: List[str] = ([url] if url else []) + list(pagination.get("urls", []))
    visited = set()
    out: List[Dict[str, Any]] = []
    examined = 0
    pages_done = 0
    more = False
    while queue and pages_done < max_pages:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)
        stub = {"source": source_name, "source_type": "html", "original_url": page_url, "source_page": page_url}
        if respect_robots and not robots_allowed(session, page_url, ua):
            log_failure(meta_dir, stub, "robots.txt disallows page")
            _bump(stats, "pages_blocked_by_robots")
            continue
        try:
            resp = polite_get(session, page_url, headers={"User-Agent": ua}, timeout=30)
            resp.raise_for_status()
        except Exception as e:  # noqa: BLE001
            log_failure(meta_dir, stub, f"{type(e).__name__}: {e}")
            _bump(stats, "pages_failed")
            continue
        pages_done += 1
        soup = BeautifulSoup(resp.text, "html.parser")

        page_title = clean_text(soup.title.string) if soup.title and soup.title.string else ""
        title, license_, artist, description = page_title, "", "", ""
        for key, sel in selectors.items():
            node = soup.select_one(sel)
            if not node:
                continue
            val = clean_text(node.get_text(" ", strip=True) or node.get("content") or "")
            if key == "license":
                license_ = val
            elif key == "artist":
                artist = val
            elif key == "description":
                description = val
            elif key == "title" and val:
                title = val  # selector now overrides <title>
        if not license_:
            meta_lic = soup.find("meta", attrs={"name": "license"})
            if meta_lic and meta_lic.get("content"):
                license_ = clean_text(meta_lic["content"])
            else:
                lic_link = soup.find("a", rel=re.compile("license", re.I))
                if lic_link:
                    license_ = clean_text(lic_link.get_text(" ", strip=True))
        if not artist:
            meta_author = soup.find("meta", attrs={"name": "author"})
            if meta_author and meta_author.get("content"):
                artist = clean_text(meta_author["content"])

        candidates: List[Dict[str, str]] = []
        if items_cfg.get("container"):
            for node in soup.select(items_cfg["container"]):
                img_node = node.select_one(items_cfg.get("image", "img"))
                src = _img_src(img_node, items_cfg.get("image_attr", ""))
                if not src:
                    continue

                def txt(key: str, _node=node) -> str:
                    s = items_cfg.get(key)
                    n = _node.select_one(s) if s else None
                    return clean_text(n.get_text(" ", strip=True)) if n else ""

                link = node.select_one(items_cfg["link"]) if items_cfg.get("link") else None
                candidates.append({
                    "img": urljoin(page_url, src), "title": txt("title"), "artist": txt("artist"),
                    "description": txt("description"), "tags": txt("tags"),
                    "detail": urljoin(page_url, link["href"]) if link is not None and link.get("href") else "",
                })
        else:
            urls: List[str] = []
            for img in soup.find_all("img"):
                s = _img_src(img)
                if s:
                    urls.append(urljoin(page_url, s))
            for a in soup.find_all("a"):
                href = a.get("href") or ""
                if href.lower().split("?")[0].endswith((".jpg", ".jpeg", ".png", ".webp", ".gif")):
                    urls.append(urljoin(page_url, href))
            for u in dict.fromkeys(urls):
                if _JUNK_URL.search(u):
                    _bump(stats, "skipped_junk_urls")
                    continue
                candidates.append({"img": u, "title": "", "artist": "", "description": "", "tags": "", "detail": ""})

        for c in tqdm(candidates, desc=f"html:{source_name}", unit="image"):
            if _limit_reached(limit, examined):
                more = True
                break
            rec = base_record(
                source=source_name, source_type="html", original_url=c["img"],
                source_page=c["detail"] or page_url,
                license=pick_license(license_, default_license),
                attribution=c["artist"] or artist, artist=c["artist"] or artist,
                title=c["title"] or title, description=c["description"] or description, tags=c["tags"],
                region=region, art_form=art_form, design_type=design_type, shape=shape,
                rights_status=rights_status,
                extra={"page_title": page_title, "page_url": page_url, "item_mode": bool(items_cfg.get("container"))},
            )
            if is_url_seen(meta_dir, c["img"], source_name):
                _bump(stats, "skipped_existing")
                continue
            examined += 1
            ingest(rec, raw_dir, meta_dir, session, out, stats, check_robots=respect_robots, min_side=min_side)

        if _limit_reached(limit, examined):
            if next_sel and soup.select_one(next_sel):
                more = True
            break
        if next_sel:
            nxt = soup.select_one(next_sel)
            href = nxt.get("href") if nxt is not None else ""
            if href:
                nu = urljoin(page_url, href)
                if nu not in visited:
                    if pages_done >= max_pages:
                        stats["truncated_by_max_pages"] = True
                    else:
                        queue.insert(0, nu)
    stats["examined"] = examined
    stats["pages_fetched"] = pages_done
    stats["truncated_by_limit"] = more
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- CSV (URLs or local files)
def collect_csv(
    session: requests.Session,
    input_path: Path,
    source_name: str = "manual_csv",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    limit: int = 0,
    respect_robots: bool = True,
    min_side: int = 0,
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """CSV columns: image_url OR image_path (local file, relative to the CSV), plus any metadata columns."""
    input_path = Path(input_path)
    if not input_path.exists():
        raise CollectorError(f"CSV not found: {input_path}")
    stats = stats if stats is not None else {}
    limit = int(limit)
    rows = read_csv_rows(input_path)
    out: List[Dict[str, Any]] = []
    dirs = ensure_dirs()
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    default_license = pick_license("", license)
    examined = 0
    more = False
    for row in tqdm(rows, desc=f"csv:{source_name}", unit="image"):
        url = row.get("image_url") or row.get("url") or ""
        local = row.get("image_path") or ""
        if not url and not local:
            continue
        if _limit_reached(limit, examined):
            more = True
            break
        local_path = None
        if local:
            lp = Path(local)
            local_path = lp if lp.is_absolute() else input_path.parent / lp
        rec = base_record(
            source=row.get("source") or source_name,
            source_type=row.get("source_type") or "manual_csv",
            original_url=url or (local_path.as_uri() if local_path else ""),
            source_page=row.get("source_page", ""),
            license=pick_license(row.get("license", ""), default_license),
            attribution=row.get("attribution", ""), artist=row.get("artist", ""),
            title=row.get("title", ""), description=row.get("description", ""), date=row.get("date", ""),
            region=row.get("region") or region, art_form=row.get("art_form") or art_form,
            design_type=row.get("design_type") or design_type, shape=row.get("shape") or shape,
            tags=row.get("tags", ""),
            rights_status=row.get("rights_status") or rights_status,
            extra={"input_csv": str(input_path)},
        )
        if is_url_seen(meta_dir, rec.get("original_url", ""), source_name):
            _bump(stats, "skipped_existing")
            continue
        examined += 1
        if local_path is not None and not url:
            try:
                raw = local_path.read_bytes()
            except OSError as e:
                log_failure(meta_dir, rec, f"{type(e).__name__}: {e}")
                _bump(stats, "failed")
                continue
            ingest_bytes(rec, raw, _ext_for(local_path.name), raw_dir, meta_dir, out, stats, min_side=min_side)
        else:
            ingest(rec, raw_dir, meta_dir, session, out, stats, check_robots=respect_robots, min_side=min_side)
    stats["examined"] = examined
    stats["truncated_by_limit"] = more
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Kaggle
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
MAX_DATASET_BYTES = int(float(os.getenv("HCC_MAX_DATASET_GB", "20")) * 1e9)


def save_dataset_card(kind: str, ident: str, card: Dict[str, Any]) -> str:
    """Write the dataset card/metadata next to the reports so the paper can cite it. Returns the path."""
    p = ROOT / "reports" / "dataset_cards" / f"{kind}__{safe_filename(ident)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(card, saved=now_iso()), indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return str(p.relative_to(ROOT))


def kaggle_api():
    """Authenticate; accepts KAGGLE_API_TOKEN, a KGAT_ token in KAGGLE_API_KEY/KAGGLE_KEY, or legacy key pairs."""
    load_env()
    for name in ("KAGGLE_API_KEY", "KAGGLE_KEY"):
        v = os.getenv(name, "")
        if v.startswith("KGAT_"):
            os.environ.setdefault("KAGGLE_API_TOKEN", v)
            os.environ.pop(name, None)
    if os.getenv("KAGGLE_API_KEY") and not os.getenv("KAGGLE_KEY"):
        os.environ["KAGGLE_KEY"] = os.environ.pop("KAGGLE_API_KEY")
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    return api


def _kaggle_card(api, dataset: str, tmp_dir: Path) -> Dict[str, Any]:
    card: Dict[str, Any] = {"ref": dataset}
    try:
        mpath = api.dataset_metadata(dataset, path=str(tmp_dir))
        mfile = Path(mpath) if mpath and Path(mpath).is_file() else next(Path(tmp_dir).glob("*metadata*.json"), None)
        if mfile:
            card["metadata"] = json.loads(Path(mfile).read_text(encoding="utf-8"))
            Path(mfile).unlink(missing_ok=True)
    except Exception as e:  # noqa: BLE001
        card["metadata_error"] = str(e)
    try:
        owner, slug = dataset.split("/", 1)
        for d in api.dataset_list(search=slug, user=owner) or []:
            if getattr(d, "ref", "") == dataset:
                for k in ("title", "subtitle", "license_name", "total_bytes", "last_updated", "usability_rating",
                          "download_count", "creator_name", "url", "current_version_number"):
                    card[k] = getattr(d, k, "")
                break
    except Exception as e:  # noqa: BLE001
        card["list_error"] = str(e)
    return card


def collect_kaggle(
    dataset: str,
    limit: int = 100,
    source_name: str = "",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if not dataset:
        raise CollectorError("kaggle needs --dataset owner/name")
    stats = stats if stats is not None else {}
    limit = int(limit)
    api = kaggle_api()
    dirs = ensure_dirs()
    source_name = source_name or safe_filename(dataset)
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    tmp_dir = dirs["raw"] / "_kaggle_tmp" / safe_filename(dataset)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    card = _kaggle_card(api, dataset, tmp_dir)
    meta = card.get("metadata") or {}
    lic_names = [l.get("name", "") for l in meta.get("licenses", []) if isinstance(l, dict)]
    ds_licence = clean_text(card.get("license_name") or (lic_names[0] if lic_names else ""))
    size = int(card.get("total_bytes") or 0)
    card_path = save_dataset_card("kaggle", dataset, card)
    if size and size > MAX_DATASET_BYTES:
        raise CollectorError(f"dataset is {size/1e9:.1f} GB > HCC_MAX_DATASET_GB; raise the cap to collect it")
    api.dataset_download_files(dataset, path=str(tmp_dir), unzip=True, quiet=True)
    files = sorted(p for p in tmp_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    total = len(files)
    if limit > 0:
        files = files[:limit]
    dataset_page = f"https://www.kaggle.com/datasets/{dataset}"
    licence_text = pick_license(ds_licence, pick_license("", license))
    citation = clean_text(meta.get("citation") or "") or f"{card.get('creator_name') or dataset.split('/')[0]}, " \
        f"\"{card.get('title') or dataset}\", Kaggle, {dataset_page}"
    out: List[Dict[str, Any]] = []
    for p in tqdm(files, desc=f"kaggle:{dataset}", unit="image"):
        rel = p.relative_to(tmp_dir).as_posix()
        folder = Path(rel).parent.as_posix()
        folder = "" if folder == "." else folder
        rec = base_record(
            source=source_name, source_type="kaggle",
            original_url=f"kaggle://{dataset}/{rel}",   # no public per-file URL exists; this is a stable locator
            source_page=dataset_page, license=licence_text,
            rights_evidence="kaggle_dataset_licence" if ds_licence else ("source_config" if licence_text else "none"),
            attribution=card.get("creator_name") or dataset, title=p.stem,
            tags=[s for s in folder.split("/") if s], platform_id=f"kaggle:{dataset}/{rel}",
            dataset_id=f"kaggle:{dataset}", dataset_version=str(card.get("current_version_number") or ""),
            dataset_licence=ds_licence, dataset_doi=clean_text(meta.get("doi") or ""),
            dataset_citation=citation, upstream_source=clean_text(meta.get("source") or ""),
            region=region, art_form=art_form, design_type=design_type, shape=shape,
            rights_status=rights_status,
            extra={"kaggle_dataset": dataset, "original_filename": p.name, "relative_path": rel,
                   "folder_label": folder.split("/")[0] if folder else "", "folder": folder,
                   "dataset_card": card_path},
        )
        ingest_bytes(rec, p.read_bytes(), p.suffix.lower(), raw_dir, meta_dir, out, stats)
    stats["examined"] = len(files)
    stats["dataset_files"] = total
    stats["truncated_by_limit"] = limit > 0 and total > limit
    shutil.rmtree(tmp_dir, ignore_errors=True)
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Zenodo
ZENODO_API = os.getenv("ZENODO_API_URL", "https://zenodo.org/api/records")


def collect_zenodo(
    session: requests.Session,
    record_id: str,
    limit: int = 0,
    source_name: str = "",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Every image in a Zenodo record, including images inside .zip/.tar archives."""
    import tarfile
    import zipfile

    stats = stats if stats is not None else {}
    limit = int(limit)
    dirs = ensure_dirs()
    source_name = source_name or f"zenodo_{record_id}"
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    r = polite_get(session, f"{ZENODO_API}/{record_id}", headers={"User-Agent": user_agent()}, timeout=60)
    r.raise_for_status()
    rec_json = r.json()
    md = rec_json.get("metadata", {})
    card_path = save_dataset_card("zenodo", record_id, rec_json)
    lic = md.get("license") or {}
    ds_licence = clean_text(lic.get("id") if isinstance(lic, dict) else lic)
    creators = [c.get("name", "") for c in md.get("creators", [])]
    doi = clean_text(rec_json.get("doi") or md.get("doi") or "")
    page = clean_text((rec_json.get("links") or {}).get("html") or f"https://zenodo.org/records/{record_id}")
    citation = f"{'; '.join(creators)} ({md.get('publication_date', '')[:4]}). {md.get('title', '')}. Zenodo. " \
               f"https://doi.org/{doi}" if doi else page
    licence_text = pick_license(ds_licence, pick_license("", license))
    common = dict(source=source_name, source_type="zenodo", source_page=page, license=licence_text,
                  rights_evidence="zenodo_record_licence" if ds_licence else "none",
                  attribution="; ".join(creators), artist="; ".join(creators),
                  dataset_id=f"zenodo:{record_id}", dataset_version=clean_text(md.get("version") or ""),
                  dataset_licence=ds_licence, dataset_doi=doi, dataset_citation=citation,
                  date=clean_text(md.get("publication_date") or ""), region=region, art_form=art_form,
                  design_type=design_type, shape=shape, rights_status=rights_status)
    out: List[Dict[str, Any]] = []
    examined = 0
    tmp_root = dirs["raw"] / "_zenodo_tmp" / record_id
    for f in rec_json.get("files", []):
        key = f.get("key") or f.get("filename") or ""
        link = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("download") or ""
        size = int(f.get("size") or 0)
        if not link or _limit_reached(limit, examined):
            continue
        ext = Path(key).suffix.lower()
        is_arch = key.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz"))
        if ext not in IMAGE_EXTS and not is_arch:
            continue
        if size > MAX_DATASET_BYTES:
            stats.setdefault("skipped_large_files", []).append(key)
            continue
        if ext in IMAGE_EXTS:
            rec = base_record(original_url=link, title=Path(key).stem, platform_id=f"zenodo:{record_id}/{key}",
                              extra={"zenodo_file": key, "dataset_card": card_path}, **common)
            examined += 1
            ingest(rec, raw_dir, meta_dir, session, out, stats)
            continue
        tmp_root.mkdir(parents=True, exist_ok=True)
        arch = tmp_root / safe_filename(key)
        with polite_get(session, link, headers={"User-Agent": user_agent()}, timeout=600, stream=True) as resp:
            resp.raise_for_status()
            with arch.open("wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
        members: List[Tuple[str, bytes]] = []
        if zipfile.is_zipfile(arch):
            with zipfile.ZipFile(arch) as z:
                for n in z.namelist():
                    if Path(n).suffix.lower() in IMAGE_EXTS and not n.startswith("__MACOSX"):
                        members.append((n, z.read(n)))
        elif tarfile.is_tarfile(arch):
            with tarfile.open(arch) as t:
                for m in t.getmembers():
                    if m.isfile() and Path(m.name).suffix.lower() in IMAGE_EXTS:
                        fo = t.extractfile(m)
                        if fo:
                            members.append((m.name, fo.read()))
        for n, raw in members:
            if _limit_reached(limit, examined):
                break
            folder = Path(n).parent.as_posix()
            rec = base_record(original_url=f"{link}#{n}", title=Path(n).stem,
                              tags=[s for s in folder.split("/") if s and s != "."],
                              platform_id=f"zenodo:{record_id}/{key}/{n}",
                              extra={"zenodo_file": key, "member": n, "folder": folder, "dataset_card": card_path},
                              **common)
            examined += 1
            ingest_bytes(rec, raw, Path(n).suffix.lower(), raw_dir, meta_dir, out, stats)
        arch.unlink(missing_ok=True)
    shutil.rmtree(tmp_root, ignore_errors=True)
    stats["examined"] = examined
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Internet Archive
ARCHIVE_SEARCH = "https://archive.org/advancedsearch.php"


def collect_archive_org(
    session: requests.Session,
    query: str,
    limit: int = 0,
    source_name: str = "archive_org",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    max_files_per_item: int = 50,
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """archive.org items matching `query` (mediatype image/texts with image files); original files only."""
    stats = stats if stats is not None else {}
    limit = int(limit)
    dirs = ensure_dirs()
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    out: List[Dict[str, Any]] = []
    examined = 0
    page = 1
    q = f"({query}) AND mediatype:(image)"
    while True:
        r = polite_get(session, ARCHIVE_SEARCH, params={"q": q, "fl[]": "identifier", "rows": 100, "page": page,
                                                        "output": "json"},
                       headers={"User-Agent": user_agent()}, timeout=60)
        r.raise_for_status()
        docs = (r.json().get("response") or {}).get("docs", [])
        if not docs:
            break
        for d in docs:
            ident = d.get("identifier")
            if not ident or _limit_reached(limit, examined):
                continue
            try:
                m = polite_get(session, f"https://archive.org/metadata/{ident}",
                               headers={"User-Agent": user_agent()}, timeout=60).json()
            except Exception as e:  # noqa: BLE001
                log_failure(meta_dir, {"source": source_name, "source_type": "archive_org",
                                       "original_url": f"https://archive.org/details/{ident}"}, str(e))
                continue
            md = m.get("metadata") or {}

            def mv(k: str) -> str:
                v = md.get(k, "")
                return join_list(v) if isinstance(v, list) else clean_text(v)

            lic_url = mv("licenseurl")
            rights = mv("rights")
            n = 0
            for f in m.get("files", []):
                name = f.get("name", "")
                if f.get("source") != "original" or Path(name).suffix.lower() not in IMAGE_EXTS:
                    continue
                if n >= max_files_per_item or _limit_reached(limit, examined):
                    break
                url = f"https://archive.org/download/{ident}/{requests.utils.quote(name)}"
                if is_url_seen(meta_dir, url, source_name):
                    _bump(stats, "skipped_existing")
                    continue
                rec = base_record(
                    source=source_name, source_type="archive_org", original_url=url,
                    source_page=f"https://archive.org/details/{ident}",
                    license=pick_license(lic_url or rights, license), license_url=lic_url,
                    rights_evidence="archive_org_item_metadata" if (lic_url or rights) else "none",
                    attribution=mv("creator"), artist=mv("creator"), uploader=mv("uploader"),
                    upload_date=mv("addeddate"), date=mv("date"), title=mv("title") or name,
                    description=html_to_text(mv("description"))[:2000], platform_tags=mv("subject").split(LIST_SEP),
                    platform_id=f"archive_org:{ident}/{name}", search_term=query,
                    upstream_source=mv("collection"),
                    region=region, art_form=art_form, design_type=design_type, shape=shape,
                    rights_status=rights_status,
                    extra={"identifier": ident, "file": name, "rights": rights, "item_size": m.get("item_size")},
                )
                examined += 1
                n += 1
                ingest(rec, raw_dir, meta_dir, session, out, stats)
        if _limit_reached(limit, examined):
            stats["truncated_by_limit"] = True
            break
        page += 1
    stats["examined"] = examined
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- Hugging Face
def _hf_ingest_local_file(local_path: Path, rel_name: str, repo_id: str, revision: str, dataset_page: str,
                          source_name: str, raw_dir: Path, meta_dir: Path, out: List[Dict[str, Any]],
                          stats: Dict[str, Any], budget: int, default_license: str, rights_status: str,
                          region: str, art_form: str, design_type: str, shape: str,
                          ds_fields: Optional[Dict[str, Any]] = None) -> int:
    """Ingest one downloaded repo file (image or parquet). Returns how many items were examined."""
    ref = revision or "main"
    folder = Path(rel_name).parent.as_posix()
    folder = "" if folder == "." else folder
    common = dict(source=source_name, source_type="huggingface", source_page=dataset_page,
                  license=default_license, attribution=repo_id, region=region, art_form=art_form,
                  design_type=design_type, shape=shape, rights_status=rights_status, **(ds_fields or {}))
    if local_path.suffix.lower() == ".parquet":
        import pandas as pd  # optional dependency (pandas + pyarrow)

        df = pd.read_parquet(local_path)
        img_cols = []
        for c in df.columns:
            nn = df[c].dropna()
            if len(nn) and isinstance(nn.iloc[0], dict) and nn.iloc[0].get("bytes"):
                img_cols.append(c)
        text_cols = [c for c in df.columns if c not in img_cols]
        n = 0
        for i in range(len(df)):
            for c in img_cols:
                if budget > 0 and n >= budget:
                    return n
                cell = df.iloc[i][c]
                raw = cell.get("bytes") if isinstance(cell, dict) else None
                if not raw:
                    continue
                row_meta = {k: (str(df.iloc[i][k])[:500]) for k in text_cols}
                desc = next((row_meta[k] for k in ("text", "caption", "prompt", "description") if k in row_meta), "")
                rec = base_record(
                    original_url=f"{dataset_page}/resolve/{ref}/{rel_name}#row={i}&col={c}",
                    title=f"{Path(rel_name).stem}_row{i}", description=desc,
                    tags=[row_meta.get(k, "") for k in ("label", "labels", "class", "category") if row_meta.get(k)],
                    platform_id=f"hf:{repo_id}/{rel_name}#{i}/{c}",
                    extra={"huggingface_repo": repo_id, "revision": revision, "file": rel_name, "row": i,
                           "column": c, "row_fields": row_meta}, **common)
                ingest_bytes(rec, raw, _ext_from_bytes(raw), raw_dir, meta_dir, out, stats)
                n += 1
        return n
    rec = base_record(
        original_url=f"{dataset_page}/resolve/{ref}/{rel_name}", title=local_path.stem,
        tags=[s for s in folder.split("/") if s], platform_id=f"hf:{repo_id}/{rel_name}",
        extra={"huggingface_repo": repo_id, "revision": revision, "original_filename": rel_name,
               "folder_label": folder.split("/")[0] if folder else "", "folder": folder}, **common)
    ingest_bytes(rec, local_path.read_bytes(), local_path.suffix.lower(), raw_dir, meta_dir, out, stats)
    return 1


def collect_huggingface(
    repo_id: str,
    limit: int = 100,
    source_name: str = "",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    token: str = "",
    license: str = "",
    rights_status: str = "",
    stats: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    if not repo_id:
        raise CollectorError("hf needs --repo_id owner/dataset")
    from huggingface_hub import HfApi, hf_hub_download

    stats = stats if stats is not None else {}
    limit = int(limit)
    api = HfApi(token=token or None)
    files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    card: Dict[str, Any] = {"repo_id": repo_id}
    revision = ""
    try:
        info = api.dataset_info(repo_id)
        revision = info.sha or ""
        cd = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
        card.update({"sha": revision, "card_data": cd, "tags": list(info.tags or []),
                     "downloads": getattr(info, "downloads", None), "author": getattr(info, "author", ""),
                     "last_modified": str(getattr(info, "last_modified", "")),
                     "citation": getattr(info, "citation", "") or cd.get("citation", "")})
    except Exception as e:  # noqa: BLE001
        card["info_error"] = str(e)
    try:
        readme = hf_hub_download(repo_id=repo_id, filename="README.md", repo_type="dataset", token=token or None)
        card["readme"] = Path(readme).read_text(encoding="utf-8", errors="replace")[:50000]
    except Exception:  # noqa: BLE001
        pass
    card_path = save_dataset_card("huggingface", repo_id, card)
    cd = card.get("card_data") or {}
    ds_lic = cd.get("license") or next((t.split(":", 1)[1] for t in card.get("tags", []) if t.startswith("license:")), "")
    ds_lic = join_list(ds_lic) if isinstance(ds_lic, list) else clean_text(ds_lic)
    if ds_lic:
        license = ds_lic
    ds_fields = {"dataset_id": f"hf:{repo_id}", "dataset_version": revision, "dataset_licence": ds_lic,
                 "dataset_citation": clean_text(card.get("citation") or "") or f"{repo_id}, Hugging Face, https://huggingface.co/datasets/{repo_id}",
                 "rights_evidence": "hf_dataset_card" if ds_lic else ("source_config" if license else "none")}
    wanted = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".parquet"))]
    dirs = ensure_dirs()
    source_name = source_name or safe_filename(repo_id)
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    dataset_page = f"https://huggingface.co/datasets/{repo_id}"
    default_license = pick_license("", license)
    out: List[Dict[str, Any]] = []
    examined = 0
    more = False
    for f in tqdm(wanted, desc=f"hf:{repo_id}", unit="file"):
        if _limit_reached(limit, examined):
            more = True
            break
        budget = (limit - examined) if limit > 0 else 0
        try:
            local = Path(hf_hub_download(repo_id=repo_id, filename=f, repo_type="dataset",
                                         token=token or None, revision=revision or None))
            examined += _hf_ingest_local_file(local, f, repo_id, revision, dataset_page, source_name, raw_dir,
                                              meta_dir, out, stats, budget, default_license, rights_status,
                                              region, art_form, design_type, shape, ds_fields)
        except Exception as e:  # noqa: BLE001
            log_failure(meta_dir, {"source": source_name, "source_type": "huggingface",
                                   "original_url": f"{dataset_page}/resolve/main/{f}", "source_page": dataset_page},
                        f"{type(e).__name__}: {e}")
            _bump(stats, "failed")
    stats["examined"] = examined
    stats["truncated_by_limit"] = more or (limit > 0 and examined >= limit and f != wanted[-1] if wanted else False)
    stats["revision"] = revision
    _finalize(stats)
    return out


# --------------------------------------------------------------------------- CLI
def main() -> None:
    parser = argparse.ArgumentParser(description="Collect images with full provenance")
    parser.add_argument("--source", required=True, help="wikimedia|openverse|europeana|html|csv|kaggle|hf")
    parser.add_argument("--query", default="")
    parser.add_argument("--category", default="", help="wikimedia category (without 'Category:')")
    parser.add_argument("--subcategory-depth", type=int, default=0)
    parser.add_argument("--url", default="", help="html page URL")
    parser.add_argument("--input", default="", help="CSV input path")
    parser.add_argument("--dataset", default="", help="kaggle owner/name")
    parser.add_argument("--repo_id", default="", help="huggingface dataset repo id")
    parser.add_argument("--limit", type=int, default=100, help="max items examined; 0 = no cap")
    parser.add_argument("--source-name", default="")
    parser.add_argument("--art-form", default="")
    parser.add_argument("--region", default="")
    parser.add_argument("--design-type", default="")
    parser.add_argument("--shape", default="")
    parser.add_argument("--license", default="", help="fallback licence text for this source")
    parser.add_argument("--rights-status", default="", help="open|restricted|all-rights-reserved|permission-required|unknown")
    parser.add_argument("--selectors", default="", help="JSON dict of page-level html selectors")
    parser.add_argument("--items", default="", help="JSON dict of per-item html selectors (container, image, title, ...)")
    parser.add_argument("--pagination", default="", help='JSON, e.g. {"next":"a.next","max_pages":20}')
    parser.add_argument("--min-side", type=int, default=64)
    parser.add_argument("--ignore-robots", action="store_true")
    parser.add_argument("--token", default="", help="optional HuggingFace token")
    args = parser.parse_args()

    session = load_session()
    source_name = args.source_name or args.source
    stats: Dict[str, Any] = {}
    meta = dict(art_form=args.art_form, region=args.region, design_type=args.design_type, shape=args.shape,
                license=args.license, rights_status=args.rights_status, stats=stats)
    if args.source == "wikimedia":
        rows = collect_wikimedia(session, query=args.query, category=args.category, limit=args.limit,
                                 source_name=source_name, subcategory_depth=args.subcategory_depth, **meta)
    elif args.source == "openverse":
        rows = collect_openverse(session, query=args.query, limit=args.limit, source_name=source_name, **meta)
    elif args.source == "europeana":
        rows = collect_europeana(session, query=args.query, limit=args.limit, source_name=source_name, **meta)
    elif args.source == "html":
        rows = collect_html(session, url=args.url, limit=args.limit, source_name=source_name,
                            selectors=json.loads(args.selectors) if args.selectors else {},
                            items=json.loads(args.items) if args.items else None,
                            pagination=json.loads(args.pagination) if args.pagination else None,
                            min_side=args.min_side, respect_robots=not args.ignore_robots, **meta)
    elif args.source == "csv":
        rows = collect_csv(session, input_path=Path(args.input), source_name=source_name, limit=args.limit,
                           respect_robots=not args.ignore_robots, **meta)
    elif args.source == "kaggle":
        rows = collect_kaggle(dataset=args.dataset, limit=args.limit, source_name=source_name, **meta)
    elif args.source == "hf":
        rows = collect_huggingface(repo_id=args.repo_id, limit=args.limit, source_name=source_name,
                                   token=args.token, **meta)
    else:
        raise CollectorError(f"Unknown source: {args.source}")
    print(f"Collected {len(rows)} new images. stats={json.dumps(stats)}")


if __name__ == "__main__":
    main()
