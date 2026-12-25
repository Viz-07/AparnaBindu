"""Global (cross-source) index of what is already in the corpus.

One image FILE per unique picture; one SIGHTING row per place it was found.

  metadata/master_metadata.csv  - one row per stored file (written when the file is first saved;
                                  build_metadata.py later rewrites it with fields merged across sightings)
  metadata/sightings.csv        - every sighting, including the first ("primary") one, with the full
                                  per-source metadata (title, tags, categories, licence, search term ...)

Matching order, cheapest first:
  1. platform_id  (e.g. commons:12345, openverse:<uuid>, europeana:/123/abc) - before any download
  2. normalised URL (original_url / download_url)                           - before any download
  3. SHA-256 of the downloaded bytes                                        - after download
A match never stores a second file; it only appends a sighting row.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

_TRACKING = ("utm_", "fbclid", "gclid")


def normalize_url(url: str) -> str:
    if not url:
        return ""
    u = url.strip()
    if "://" not in u:
        return u
    p = urlparse(u)
    q = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not k.lower().startswith(_TRACKING)]
    scheme = "https" if p.scheme in ("http", "https") else p.scheme
    return urlunparse((scheme, p.netloc.lower(), p.path, "", urlencode(q), p.fragment))


def sighting_id(source: str, url: str, platform_id: str = "") -> str:
    key = f"{source}|{platform_id or normalize_url(url)}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _platform_id_from_row(row: Dict[str, Any]) -> str:
    pid = row.get("platform_id") or ""
    if pid:
        return pid
    try:  # pilot rows: id only inside the `extra` JSON
        extra = json.loads(row.get("extra") or "{}")
    except Exception:
        return ""
    if extra.get("wikimedia_pageid"):
        return f"commons:{extra['wikimedia_pageid']}"
    if extra.get("openverse_id"):
        return f"openverse:{extra['openverse_id']}"
    if extra.get("europeana_id"):
        return f"europeana:{extra['europeana_id']}"
    return ""


class CorpusIndex:
    def __init__(self, meta_dir: Path) -> None:
        self.meta_dir = Path(meta_dir)
        self.by_sha: Dict[str, Tuple[str, str]] = {}      # sha256 -> (image_id, file_path)
        self.by_pid: Dict[str, str] = {}                  # platform_id -> image_id
        self.by_url: Dict[str, str] = {}                  # normalised url -> image_id
        self.files: Dict[str, str] = {}                   # image_id -> file_path
        self.sightings: set[str] = set()                  # sighting_id
        self.source_urls: set[Tuple[str, str]] = set()    # (source, normalised url)
        self._load()

    # ------------------------------------------------------------------ loading
    def _rows(self, name: str) -> Iterable[Dict[str, str]]:
        p = self.meta_dir / name
        if not p.exists():
            return []
        with p.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _load(self) -> None:
        for row in self._rows("master_metadata.csv"):
            iid, sha, fp = row.get("image_id", ""), row.get("sha256", ""), row.get("file_path", "")
            if not iid:
                continue
            if sha and sha not in self.by_sha:
                self.by_sha[sha] = (iid, fp)
            self.files.setdefault(iid, fp)
            self._index_keys(row, iid)
        for row in self._rows("sightings.csv"):
            iid = row.get("canonical_image_id") or row.get("image_id", "")
            if not iid:
                continue
            self.sightings.add(row.get("sighting_id", ""))
            self._index_keys(row, iid)

    def _index_keys(self, row: Dict[str, Any], iid: str) -> None:
        pid = _platform_id_from_row(row)
        if pid:
            self.by_pid.setdefault(pid, iid)
        src = row.get("source", "")
        for k in ("original_url", "download_url"):
            u = normalize_url(row.get(k, ""))
            if u:
                self.by_url.setdefault(u, iid)
                self.source_urls.add((src, u))

    # ------------------------------------------------------------------ queries
    def already_recorded(self, rec: Dict[str, Any]) -> bool:
        """This exact (source, item) was recorded in an earlier run -> nothing to do."""
        sid = sighting_id(rec.get("source", ""), rec.get("original_url", ""), rec.get("platform_id", ""))
        if sid in self.sightings:
            return True
        return (rec.get("source", ""), normalize_url(rec.get("original_url", ""))) in self.source_urls

    def match_before_download(self, rec: Dict[str, Any]) -> Optional[Tuple[str, str]]:
        pid = rec.get("platform_id", "")
        if pid and pid in self.by_pid:
            return self.by_pid[pid], "platform_id"
        for k in ("original_url", "download_url"):
            u = normalize_url(rec.get(k, ""))
            if u and u in self.by_url:
                return self.by_url[u], "url"
        return None

    def match_sha(self, sha: str) -> Optional[Tuple[str, str]]:
        return self.by_sha.get(sha)

    # ------------------------------------------------------------------ updates
    def register_file(self, rec: Dict[str, Any]) -> None:
        iid = rec["image_id"]
        self.by_sha.setdefault(rec.get("sha256", ""), (iid, rec.get("file_path", "")))
        self.files.setdefault(iid, rec.get("file_path", ""))
        self._index_keys(rec, iid)

    def add_sighting(self, rec: Dict[str, Any], canonical_id: str, match_type: str, fields: list) -> Dict[str, Any]:
        from provenance_utils import append_row_ext, _now  # local import: avoid cycles

        row = dict(rec)
        row["sighting_id"] = sighting_id(rec.get("source", ""), rec.get("original_url", ""), rec.get("platform_id", ""))
        row["canonical_image_id"] = canonical_id
        row["image_id"] = canonical_id
        row["match_type"] = match_type
        row["sighting_time"] = _now()
        row.setdefault("file_path", self.files.get(canonical_id, ""))
        if not row.get("file_path"):
            row["file_path"] = self.files.get(canonical_id, "")
        if row["sighting_id"] in self.sightings:
            return row
        append_row_ext(self.meta_dir / "sightings.csv", row, SIGHTING_PREFIX + list(fields))
        self.sightings.add(row["sighting_id"])
        self._index_keys(row, canonical_id)
        return row


SIGHTING_PREFIX = ["sighting_id", "canonical_image_id", "match_type", "sighting_time"]

_INDEXES: Dict[str, CorpusIndex] = {}


def get_index(meta_dir: Path) -> CorpusIndex:
    key = str(Path(meta_dir).resolve())
    if key not in _INDEXES:
        _INDEXES[key] = CorpusIndex(Path(meta_dir))
    return _INDEXES[key]


def reset_indexes() -> None:
    _INDEXES.clear()
