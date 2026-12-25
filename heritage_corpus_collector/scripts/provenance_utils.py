"""Helpers added by the patch set (no dependency on your common.py).

- rights classification (controlled vocabulary, most-conservative-wins)
- polite fetching: per-host delay + robots.txt
- failure / duplicate-provenance logs
- header-aware CSV append (safe when columns are added later)
"""
from __future__ import annotations

import csv
import sys as _sys
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List
from urllib import robotparser
from urllib.parse import urlparse

csv.field_size_limit(min(_sys.maxsize, 2**31 - 1))

# --------------------------------------------------------------------------- rights
# Ordered from least to most restrictive. "unknown" is NOT safe to treat as open.
RIGHTS_ORDER = {
    "open": 0,
    "restricted": 1,
    "unknown": 2,
    "permission-required": 3,
    "all-rights-reserved": 4,
}
_PLACEHOLDER_WORDS = ("verify", "varies", "check", "tbd", "unknown", "n/a", "dataset-level")
_OPENVERSE_CODE = re.compile(r"^(by|by-sa|by-nc|by-nd|by-nc-sa|by-nc-nd|cc0|pdm)(\s+[0-9.]+)?$")


def is_placeholder_license(text: Any) -> bool:
    t = str(text or "").strip().lower()
    return (not t) or any(w in t for w in _PLACEHOLDER_WORDS)


def classify_rights(license_text: Any) -> str:
    """Map a free-text licence / rights URL to the controlled vocabulary.

    open = CC0 / public domain / CC BY / CC BY-SA (attribution or share-alike still apply)
    restricted = any CC licence with NC or ND
    """
    t = str(license_text or "").strip().lower()
    if not t or is_placeholder_license(t):
        return "unknown"
    if "all rights reserved" in t or t.startswith("\u00a9"):
        return "all-rights-reserved"
    if "permission" in t:
        return "permission-required"
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z0-9\-]+)", t)
    if m:
        if m.group(1) == "publicdomain":
            return "open"
        t = "cc " + m.group(2).replace("-", " ")
    elif "rightsstatements.org" in t:
        return "all-rights-reserved" if re.search(r"/inc(-|/)", t) else "unknown"
    elif _OPENVERSE_CODE.match(t):
        t = "cc " + t
    tokens = set(re.split(r"[^a-z0-9]+", t)) - {""}
    if tokens & {"nc", "nd"}:
        return "restricted"
    if "cc0" in tokens or "pdm" in tokens or "pd" in tokens or {"public", "domain"} <= tokens:
        return "open"
    if "cc" in tokens and (tokens & {"by", "sa", "zero"}):
        return "open"
    return "unknown"


def resolve_rights(license_text: Any, declared: str = "") -> str:
    """Most restrictive of (derived from licence text, declared per source in YAML)."""
    derived = classify_rights(license_text)
    d = (declared or "").strip().lower()
    if d not in RIGHTS_ORDER:
        return derived
    return max((derived, d), key=lambda v: RIGHTS_ORDER[v])


_FAMILY_FLAGS = {
    # family: (commercial_ok, derivatives_ok, redistribution_ok)
    "cc0": ("yes", "yes", "yes"),
    "pd": ("yes", "yes", "yes"),
    "by": ("yes", "yes", "yes"),
    "by-sa": ("yes", "yes", "yes"),
    "gfdl": ("yes", "yes", "yes"),
    "other-open": ("yes", "yes", "yes"),
    "by-nc": ("no", "yes", "yes"),
    "by-nc-sa": ("no", "yes", "yes"),
    "by-nd": ("yes", "no", "yes"),
    "by-nc-nd": ("no", "no", "yes"),
    "noc-nc": ("no", "yes", "yes"),
    "arr": ("no", "no", "no"),
    "unknown": ("unknown", "unknown", "unknown"),
}


def license_family(license_text: Any, license_url: Any = "") -> str:
    """Normalise free-text licence (+ optional URL) to one family label (see _FAMILY_FLAGS)."""
    t = f"{license_text or ''} {license_url or ''}".strip().lower()
    if not t or (is_placeholder_license(license_text) and not license_url):
        return "unknown"
    if "all rights reserved" in t or "/inc/" in t or "/inc-" in t or t.startswith("\u00a9") or t.strip() == "arr":
        return "arr"
    if "rightsstatements.org" in t:
        if "noc-nc" in t:
            return "noc-nc"
        if "/noc-" in t:
            return "pd"
        return "unknown"
    m = re.search(r"creativecommons\.org/(licenses|publicdomain)/([a-z0-9\-]+)", t)
    if m:
        if m.group(1) == "publicdomain":
            return "cc0" if "zero" in m.group(2) else "pd"
        code = m.group(2)
    else:
        code = t
    tokens = set(re.split(r"[^a-z0-9]+", code)) - {""}
    if "cc0" in tokens or "zero" in tokens:
        return "cc0"
    if tokens & {"pdm", "pd"} or {"public", "domain"} <= tokens or re.search(r"\bpd-", t) or "no known copyright" in t:
        return "pd"
    if "gfdl" in tokens or "fdl" in tokens:
        return "gfdl"
    if "by" in tokens or "attribution" in tokens or "cc" in tokens or "sa" in tokens:
        nc = bool(tokens & {"nc", "noncommercial"})
        nd = bool(tokens & {"nd", "noderivatives", "noderivs"})
        sa = bool(tokens & {"sa", "sharealike"})
        fam = "by" + ("-nc" if nc else "") + ("-nd" if nd else ("-sa" if sa else ""))
        return fam
    if tokens & {"mit", "apache", "odbl", "odc", "cdla", "openrail", "artistic"}:
        return "other-open"
    return "unknown"


def license_flags(family: str) -> Dict[str, str]:
    c, d, r = _FAMILY_FLAGS.get(family, _FAMILY_FLAGS["unknown"])
    return {"commercial_ok": c, "derivatives_ok": d, "redistribution_ok": r}


# --------------------------------------------------------------------------- polite fetching
class _Polite:
    """Per-host spacing that adapts: 429/503 doubles a host's delay (max 30 s), successes decay it back."""

    def __init__(self) -> None:
        self._last: Dict[str, float] = {}
        self._extra: Dict[str, float] = {}
        self._robots: Dict[str, robotparser.RobotFileParser] = {}

    @property
    def delay(self) -> float:
        try:
            return float(os.getenv("HCC_REQUEST_DELAY", "0.5"))
        except ValueError:
            return 0.5

    def host_delay(self, host: str) -> float:
        return self.delay + self._extra.get(host, 0.0)

    def wait(self, url: str) -> None:
        host = urlparse(url).netloc
        d = self.host_delay(host)
        last = self._last.get(host)
        if d > 0 and last is not None:
            gap = d - (time.monotonic() - last)
            if gap > 0:
                time.sleep(gap)
        self._last[host] = time.monotonic()

    def penalize(self, url: str) -> None:
        host = urlparse(url).netloc
        self._extra[host] = min(30.0, max(1.0, self._extra.get(host, 0.0) * 2))

    def reward(self, url: str) -> None:
        host = urlparse(url).netloc
        if host in self._extra:
            self._extra[host] *= 0.97
            if self._extra[host] < 0.05:
                del self._extra[host]


POLITE = _Polite()
MAX_RETRY_AFTER = float(os.getenv("HCC_MAX_RETRY_AFTER", "600"))
THROTTLE_LOG: List[Dict[str, Any]] = []


def polite_get(session, url: str, max_throttle_retries: int = 6, **kwargs):
    """GET with per-host spacing. 429/503: honour Retry-After (capped), back off, retry.

    If the server asks to wait longer than HCC_MAX_RETRY_AFTER seconds, the throttled response is
    returned so the caller can stop that source instead of blocking the whole run.
    """
    r = None
    for attempt in range(max_throttle_retries + 1):
        POLITE.wait(url)
        r = session.get(url, **kwargs)
        if r.status_code not in (429, 503):
            if r.status_code < 400:
                POLITE.reward(url)
            return r
        POLITE.penalize(url)
        ra = (r.headers.get("Retry-After") or "").strip()
        wait = float(ra) if ra.replace(".", "", 1).isdigit() else min(300.0, 5.0 * (2 ** attempt))
        THROTTLE_LOG.append({"time": _now(), "host": urlparse(url).netloc, "status": r.status_code,
                             "retry_after": ra, "attempt": attempt})
        if wait > MAX_RETRY_AFTER or attempt == max_throttle_retries:
            return r
        r.close()
        time.sleep(wait)
    return r


def robots_allowed(session, url: str, user_agent: str) -> bool:
    """robots.txt check. 4xx -> allow; 5xx or network error -> disallow (fail closed)."""
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    rp = POLITE._robots.get(base)
    if rp is None:
        rp = robotparser.RobotFileParser()
        try:
            r = polite_get(session, base + "/robots.txt", headers={"User-Agent": user_agent}, timeout=15)
            if r.status_code >= 500:
                rp.disallow_all = True
            elif r.status_code >= 400:
                rp.allow_all = True
            else:
                rp.parse(r.text.splitlines())
                rp.modified()
        except Exception:
            rp.disallow_all = True
        POLITE._robots[base] = rp
    return rp.can_fetch(user_agent, url)


# --------------------------------------------------------------------------- resume support
_SEEN_URLS: dict[str, set[tuple[str, str]]] = {}


def _load_seen_urls(meta_csv: Path) -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    try:
        with meta_csv.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                u = row.get("original_url")
                if u:
                    keys.add((row.get("source", ""), u))
    except Exception:
        pass
    return keys


def _seen_cache(meta_dir) -> set[tuple[str, str]]:
    meta_csv = (Path(meta_dir) / "master_metadata.csv").resolve()
    key = str(meta_csv)
    if key not in _SEEN_URLS:
        _SEEN_URLS[key] = _load_seen_urls(meta_csv)
    return _SEEN_URLS[key]


def is_url_seen(meta_dir, url: str, source: str = "") -> bool:
    """True if (source, original_url) already appears in metadata/master_metadata.csv.

    Loaded once per metadata directory per process and updated via mark_url_seen()
    on each successful save. Scoped by source so distinct sources that reference
    the same URL retain their own provenance.
    """
    return bool(url) and (source, url) in _seen_cache(meta_dir)


def mark_url_seen(url: str, source: str = "", meta_dir=None) -> None:
    """Record a newly saved (source, URL) so later items in the same run skip it."""
    if not url:
        return
    if meta_dir is not None:
        _seen_cache(meta_dir).add((source, url))
        return
    for keys in _SEEN_URLS.values():
        keys.add((source, url))


# --------------------------------------------------------------------------- logs / CSV
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class file_lock:
    """Cross-process lock (lock file created with O_EXCL); several collectors may append to the same CSV."""

    def __init__(self, path: Path, stale_after: float = 120.0) -> None:
        self.lock = Path(str(path) + ".lock")
        self.stale_after = stale_after

    def __enter__(self):
        self.lock.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        while True:
            try:
                fd = os.open(str(self.lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.lock.stat().st_mtime > self.stale_after:
                        self.lock.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() - t0 > 600:
                    raise TimeoutError(f"could not lock {self.lock}")
                time.sleep(0.02)

    def __exit__(self, *exc) -> None:
        try:
            self.lock.unlink(missing_ok=True)
        except OSError:
            pass


def _append_fixed(path: Path, fields: List[str], row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        new = (not path.exists()) or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in fields})


FAILURE_FIELDS = ["time", "source", "source_type", "original_url", "source_page", "error"]
PROVENANCE_FIELDS = [
    "time", "status", "image_id", "sha256", "kept_file", "source", "source_type",
    "original_url", "source_page", "license", "rights_status", "attribution",
]


def log_failure(meta_dir: Path, rec: Dict[str, Any], error: str) -> None:
    row = dict(rec)
    row.update({"time": _now(), "error": str(error)[:500]})
    _append_fixed(Path(meta_dir) / "collection_failures.csv", FAILURE_FIELDS, row)


def log_provenance_link(meta_dir: Path, rec: Dict[str, Any], status: str, kept_file: str) -> None:
    row = dict(rec)
    row.update({"time": _now(), "status": status, "kept_file": kept_file})
    _append_fixed(Path(meta_dir) / "provenance_links.csv", PROVENANCE_FIELDS, row)


def append_row_ext(path: Path, rec: Dict[str, Any], fields: Iterable[str]) -> None:
    """Append one row (under a cross-process lock); migrate an older/narrower header first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        _append_row_ext_unlocked(path, rec, list(fields))


_HEADER_CACHE: Dict[str, List[str]] = {}


def _append_row_ext_unlocked(path: Path, rec: Dict[str, Any], fields: List[str]) -> None:
    key = str(path.resolve())  # header is re-read every time: another process may have rewritten the file
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        missing = [c for c in fields if c not in header]
        if missing:
            with path.open("r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            header = header + missing
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)
        with path.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
            w.writerow({k: rec.get(k, "") for k in header})
        _HEADER_CACHE[key] = header
    else:
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerow({k: rec.get(k, "") for k in fields})
        _HEADER_CACHE[key] = fields
