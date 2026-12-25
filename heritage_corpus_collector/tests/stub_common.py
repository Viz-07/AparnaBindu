"""TEST-ONLY stand-in for your real scripts/common.py (which was not uploaded).
Signatures are inferred from how the other scripts call it. Do NOT copy this over your own common.py."""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import requests
import yaml
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]


class CollectorError(RuntimeError):
    pass


def ensure_dirs() -> dict:
    d = {"raw": ROOT / "data" / "raw", "processed": ROOT / "data" / "processed", "metadata": ROOT / "metadata",
         "logs": ROOT / "logs", "reports": ROOT / "reports"}
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def load_env() -> None:
    return None


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_csv_rows(path):
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def safe_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[:120] or "unnamed"


def save_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def session_with_retries() -> requests.Session:
    s = requests.Session()
    r = Retry(total=2, backoff_factor=0.1, status_forcelist=[500, 502, 503, 504])
    s.mount("http://", HTTPAdapter(max_retries=r))
    s.mount("https://", HTTPAdapter(max_retries=r))
    return s


def user_agent() -> str:
    return "HeritageCorpusCollectorTest/0.1 (smoke test)"


def validate_image(path):
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        return im.width, im.height, im.format or ""
