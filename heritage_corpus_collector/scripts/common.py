"""Shared utilities for the heritage corpus collector."""
from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse, urljoin, urlunparse

import requests
from PIL import Image
from dotenv import load_dotenv

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
PARENT_ENV_FILE = ROOT.parent / ".env"


class CollectorError(RuntimeError):
    pass


def load_env() -> None:
    for env_file in (ENV_FILE, PARENT_ENV_FILE):
        if env_file.exists():
            load_dotenv(env_file, override=False)


def load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:
        raise CollectorError("PyYAML is required to read config files. Run `pip install PyYAML`.")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: Path, data: Dict[str, Any]) -> None:
    if yaml is None:
        raise CollectorError("PyYAML is required to write config files. Run `pip install PyYAML`.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def slugify(value: str, max_len: int = 80) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return value[:max_len] or "unnamed"


def ensure_dirs() -> Dict[str, Path]:
    paths = {
        "raw": ROOT / "data" / "raw",
        "processed": ROOT / "data" / "processed",
        "metadata": ROOT / "metadata",
        "logs": ROOT / "logs",
        "reports": ROOT / "reports",
        "config": ROOT / "config",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def session_with_retries(total: int = 3, backoff: float = 0.5) -> requests.Session:
    s = requests.Session()
    try:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        retry = Retry(
            total=total,
            connect=total,
            read=total,
            backoff_factor=backoff,
            status_forcelist=(500, 502, 504),  # 429/503 handled (Retry-After, capped) in provenance_utils.polite_get
            respect_retry_after_header=False,
            allowed_methods=("GET", "HEAD", "POST"),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_maxsize=8)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
    except Exception:
        pass
    return s


def user_agent() -> str:
    load_env()
    return (
        os.getenv("HERITAGE_COLLECTOR_USER_AGENT")
        or os.getenv("WIKIMEDIA_USER_AGENT")
        or "HeritageCorpusCollector/0.1 (academic research; contact: heritage-collector@users.noreply.github.com)"
    )


def request_json(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    session: Optional[requests.Session] = None,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    s = session or session_with_retries()
    h = {"User-Agent": user_agent()}
    if headers:
        h.update(headers)
    r = s.get(url, params=params, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.json()


def download_file(
    url: str,
    dest_dir: Path,
    session: Optional[requests.Session] = None,
    timeout: float = 30.0,
    referer: str = "",
) -> Tuple[Path, Dict[str, Any]]:
    s = session or session_with_retries()
    dest_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": user_agent()}
    if referer:
        headers["Referer"] = referer
    with s.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=True) as r:
        r.raise_for_status()
        raw = r.content
    h = hashlib.sha256(raw).hexdigest()
    content_type = r.headers.get("Content-Type", "")
    ext = Path(urlparse(url).path).suffix.lower()
    if not ext or len(ext) > 6:
        ext = mimetypes.guess_extension(content_type.split(";")[0].strip()) or ".bin"
    out_path = dest_dir / f"{h}{ext}"
    if not out_path.exists():
        out_path.write_bytes(raw)
    return out_path, {
        "sha256": h,
        "bytes": len(raw),
        "content_type": content_type,
        "final_url": r.url,
    }


def validate_image(path: Path) -> Tuple[int, int, str]:
    try:
        with Image.open(path) as im:
            im.load()
            return im.width, im.height, im.format or ""
    except Exception as e:
        raise CollectorError(f"Invalid image {path}: {e}") from e


def append_row(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    fieldnames = list(row.keys())
    if file_exists:
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as f:
                fieldnames = list(csv.DictReader(f).fieldnames or [])
        except Exception:
            fieldnames = list(row.keys())
    for k in row:
        if k not in fieldnames:
            fieldnames.append(k)
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def append_rows(csv_path: Path, rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        append_row(csv_path, row)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)


def safe_filename(value: str, max_len: int = 80) -> str:
    return slugify(value, max_len)


def html_to_text(value: str) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", value)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_json_or_empty(text: str) -> Dict[str, Any]:
    try:
        return json.loads(text) if text else {}
    except Exception:
        return {}


def url_hostname(url: str) -> str:
    return urlparse(url).netloc.lower()


def absolute_url(base: str, maybe_relative: str) -> str:
    return urljoin(base, maybe_relative)


def same_domain(a: str, b: str) -> bool:
    return url_hostname(a) == url_hostname(b)


def strip_query(url: str) -> str:
    p = urlparse(url)
    return urlunparse((p.scheme, p.netloc, p.path, "", "", ""))
