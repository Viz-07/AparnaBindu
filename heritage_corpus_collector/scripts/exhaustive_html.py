"""Exhaustive HTML image scraper for arbitrary gallery/archive sites.

Designed for sites like dsource.in, sahapedia.org, handicrafts.gov.in,
and general HTML pages where images are embedded in varying structures.

Features:
  - Discovers images from <img src>, data-src, data-original, <picture> source,
    <a href> to image files, and CSS background-image (inline style).
  - Per-site selector config (container, image, title, artist, license, link).
  - Pagination: follows "next" links up to max_pages.
  - robots.txt fail-closed, per-host delay, junk URL filter.
  - Every downloaded image gets a sidecar JSON + master_metadata.csv row
    including source_page (the page it was found on) and original_category_url.
  - Failures logged to metadata/collection_failures.csv; collection continues.

Usage:
  python scripts/exhaustive_html.py --url "https://example.com/gallery" \
    --source-name "my_source" --selectors '{"container": ".gallery-item", "image": "img", "title": "h3"}' \
    --pagination '{"next": "a.next", "max_pages": 10}' \
    --min-side 64 --limit 0

Or run from config/sources.yaml using type=html with items/pagination keys.
"""
from __future__ import annotations

import argparse
import io
import json
import mimetypes
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

from common import (  # your existing helpers
    CollectorError,
    ensure_dirs,
    load_env,
    now_iso,
    safe_filename,
    save_json,
    session_with_retries,
    user_agent,
    validate_image,
)
from provenance_utils import (
    append_row_ext,
    is_placeholder_license,
    log_failure,
    log_provenance_link,
    mark_url_seen,
    polite_get,
    resolve_rights,
    robots_allowed,
)

ROOT = Path(__file__).resolve().parents[1]

# Storage, global dedup, sightings and the metadata schema are shared with collect.py
from collect import (  # noqa: E402
    META_FIELDS, _bump, _finalize, _limit_reached, base_record, clean_text, ingest, is_url_seen, pick_license,
)

MAX_BYTES = int(__import__("os").getenv("HCC_MAX_BYTES", str(80 * 1024 * 1024)))
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
_JUNK_URL = re.compile(
    r"(logo|icon|sprite|avatar|favicon|banner|spinner|loading|placeholder|\.svg($|\?))",
    re.I,
)



class DuplicateImage(Exception):
    pass


# ---------------------------------------------------------------------------
# Image URL extraction from HTML (exhaustive)
# ---------------------------------------------------------------------------

def extract_image_urls(soup: BeautifulSoup, page_url: str,
                       items_cfg: Optional[Dict[str, str]] = None,
                       junk_filter: bool = True,
                       stats: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """Extract every image candidate from a page, with per-item metadata when possible.

    Returns list of dicts: {img, title, artist, description, tags, detail, source_element}
    """
    candidates: List[Dict[str, str]] = []
    seen_img_urls: set[str] = set()

    def add(img_url: str, title: str = "", artist: str = "", desc: str = "",
            tags: str = "", detail: str = "", source_element: str = "img") -> None:
        if not img_url or img_url in seen_img_urls:
            return
        if junk_filter and _JUNK_URL.search(img_url):
            if stats is not None:
                _bump(stats, "skipped_junk_urls")
            return
        seen_img_urls.add(img_url)
        candidates.append({
            "img": img_url,
            "title": title,
            "artist": artist,
            "description": desc,
            "tags": tags,
            "detail": detail,
            "source_element": source_element,
        })

    # 1. Per-item container mode (structured galleries)
    if items_cfg and items_cfg.get("container"):
        src_attrs = ["data-src", "data-original", "data-lazy-src", "src"]
        if items_cfg.get("image_attr"):
            src_attrs = [items_cfg["image_attr"]] + [a for a in src_attrs if a != items_cfg["image_attr"]]
        for node in soup.select(items_cfg["container"]):
            img_node = node.select_one(items_cfg.get("image", "img")) if items_cfg.get("image") else node.find("img")
            src = ""
            for candidate_node in [img_node, node]:
                if candidate_node is None:
                    continue
                for attr in src_attrs:
                    v = (candidate_node.get(attr) or "").strip()
                    if v and not v.startswith("data:"):
                        src = v
                        break
                if src:
                    break
            if not src:
                continue
            img_url = urljoin(page_url, src)

            sub_soup = None
            if items_cfg.get("sub_html_attr"):
                raw_sub = node.get(items_cfg["sub_html_attr"], "")
                if raw_sub:
                    sub_soup = BeautifulSoup(raw_sub, "html.parser")

            def txt(key: str) -> str:
                s = items_cfg.get(key)
                if not s:
                    return ""
                n = node.select_one(s)
                if n is None and sub_soup is not None:
                    n = sub_soup.select_one(s)
                return clean_text(n.get_text(" ", strip=True)) if n else ""

            link = node.select_one(items_cfg["link"]) if items_cfg.get("link") else None
            detail = urljoin(page_url, link["href"]) if link and link.get("href") else ""
            add(img_url, title=txt("title"), artist=txt("artist"), desc=txt("description"),
                tags=txt("tags"), detail=detail, source_element="container")
        return candidates

    # 2. Exhaustive: all <img> tags
    for img in soup.find_all("img"):
        src = ""
        for attr in ["data-src", "data-original", "data-lazy-src", "src"]:
            v = (img.get(attr) or "").strip()
            if v and not v.startswith("data:"):
                src = v
                break
        if not src:
            continue
        # Also check srcset for higher-res candidate
        srcset = img.get("srcset", "")
        if srcset:
            # Take the last (usually largest) entry
            parts = [p.strip().split(" ")[0] for p in srcset.split(",") if p.strip()]
            if parts:
                src = parts[-1]
        img_url = urljoin(page_url, src)
        add(img_url, source_element="img")

    # 3. <picture> / <source> tags (responsive images)
    for source in soup.find_all("source"):
        srcset = source.get("srcset", "")
        if srcset:
            parts = [p.strip().split(" ")[0] for p in srcset.split(",") if p.strip()]
            if parts:
                img_url = urljoin(page_url, parts[-1])
                add(img_url, source_element="picture_source")
        src = source.get("src", "")
        if src:
            add(urljoin(page_url, src), source_element="picture_source")

    # 4. <a href> to image files
    for a in soup.find_all("a"):
        href = a.get("href") or ""
        if not href:
            continue
        href = href.strip()
        if Path(href.lower().split("?")[0]).suffix in IMAGE_EXTS:
            add(urljoin(page_url, href), source_element="a_link",
                title=clean_text(a.get_text(" ", strip=True)))

    # 5. Inline style background-image (limited, but catches some galleries)
    for tag in soup.find_all(style=True):
        style = tag.get("style", "")
        m = re.search(r"background-image:\s*url\(['\"]?([^'\"]+)['\"]?\)", style, re.I)
        if m:
            add(urljoin(page_url, m.group(1)), source_element="inline_style")

    return candidates


# ---------------------------------------------------------------------------
# Main collector
# ---------------------------------------------------------------------------

def collect_exhaustive_html(
    session: requests.Session,
    url: str,
    limit: int = 0,
    source_name: str = "",
    art_form: str = "",
    region: str = "",
    design_type: str = "",
    shape: str = "",
    license: str = "",
    rights_status: str = "",
    selectors: Optional[Dict[str, str]] = None,
    items: Optional[Dict[str, str]] = None,
    pagination: Optional[Dict[str, Any]] = None,
    min_side: int = 64,
    respect_robots: bool = True,
    stats: Optional[Dict[str, Any]] = None,
    original_category_url: str = "",
) -> List[Dict[str, Any]]:
    """Exhaustively scrape images from one or more HTML pages.

    pagination: {"next": "a.next-selector", "max_pages": 20, "urls": ["page1", "page2"]}
    """
    pagination = pagination or {}
    selectors = selectors or {}
    items_cfg = items or {}
    max_pages = max(1, int(pagination.get("max_pages", 1)))
    next_sel = pagination.get("next", "")
    stats = stats if stats is not None else {}
    limit = int(limit)

    dirs = ensure_dirs()
    source_name = source_name or safe_filename(urlparse(url or pagination.get("urls", [""])[0]).netloc)
    raw_dir = dirs["raw"] / source_name
    meta_dir = dirs["metadata"]
    default_license = pick_license("", license)
    ua = user_agent()

    queue: List[str] = ([url] if url else []) + list(pagination.get("urls", []))
    visited: set[str] = set()
    out: List[Dict[str, Any]] = []
    examined = 0
    pages_done = 0
    more = False

    while queue and pages_done < max_pages:
        page_url = queue.pop(0)
        if page_url in visited:
            continue
        visited.add(page_url)

        stub = {"source": source_name, "source_type": "html", "original_url": page_url,
                "source_page": page_url}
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

        # Page-level metadata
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
                title = val
        if not license_:
            meta_lic = soup.find("meta", attrs={"name": "license"})
            if meta_lic and meta_lic.get("content"):
                license_ = clean_text(meta_lic["content"])
        if not artist:
            meta_author = soup.find("meta", attrs={"name": "author"})
            if meta_author and meta_author.get("content"):
                artist = clean_text(meta_author["content"])

        # Extract all image candidates from this page
        candidates = extract_image_urls(soup, page_url, items_cfg=items_cfg, stats=stats)

        for c in tqdm(candidates, desc=f"html:{source_name}", unit="image"):
            if _limit_reached(limit, examined):
                more = True
                break
            if is_url_seen(meta_dir, c["img"], source_name):
                _bump(stats, "skipped_existing")
                continue
            rec = base_record(
                source=source_name, source_type="html", original_url=c["img"],
                source_page=c["detail"] or page_url,
                license=pick_license(license_, default_license),
                rights_evidence="html_page_meta" if pick_license(license_, "") else (
                    "source_config" if default_license else "none"),
                search_term=original_category_url or page_url,
                attribution=c["artist"] or artist, artist=c["artist"] or artist,
                title=c["title"] or title, description=c["description"] or description,
                tags=c["tags"],
                region=region, art_form=art_form, design_type=design_type, shape=shape,
                rights_status=rights_status,
                extra={
                    "page_title": page_title,
                    "page_url": page_url,
                    "original_category_url": original_category_url or page_url,
                    "item_mode": bool(items_cfg.get("container")),
                    "source_element": c.get("source_element", "img"),
                },
            )
            examined += 1
            ingest(rec, raw_dir, meta_dir, session, out, stats,
                   check_robots=respect_robots, min_side=min_side)

        if _limit_reached(limit, examined):
            more = True
            break

        # Follow pagination link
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Exhaustive HTML image scraper")
    parser.add_argument("--url", required=True, help="Starting page URL")
    parser.add_argument("--source-name", default="", help="Override source name")
    parser.add_argument("--limit", type=int, default=0, help="max items examined; 0 = no cap")
    parser.add_argument("--min-side", type=int, default=64)
    parser.add_argument("--selectors", default="", help='JSON: {"container": ".item", "image": "img", ...}')
    parser.add_argument("--items", default="", help='JSON per-item selectors')
    parser.add_argument("--pagination", default="", help='JSON: {"next": "a.next", "max_pages": 10}')
    parser.add_argument("--art-form", default="")
    parser.add_argument("--region", default="")
    parser.add_argument("--license", default="", help="fallback licence text")
    parser.add_argument("--rights-status", default="", help="open|restricted|all-rights-reserved|permission-required|unknown")
    parser.add_argument("--ignore-robots", action="store_true")
    args = parser.parse_args()

    session = session_with_retries()
    load_env()
    selectors = json.loads(args.selectors) if args.selectors else {}
    items = json.loads(args.items) if args.items else None
    pagination = json.loads(args.pagination) if args.pagination else None
    stats: Dict[str, Any] = {}

    rows = collect_exhaustive_html(
        session, url=args.url, limit=args.limit, source_name=args.source_name,
        art_form=args.art_form, region=args.region, license=args.license,
        rights_status=args.rights_status, selectors=selectors, items=items,
        pagination=pagination, min_side=args.min_side,
        respect_robots=not args.ignore_robots, stats=stats,
    )
    print(f"Collected {len(rows)} new images. stats={json.dumps(stats)}")


if __name__ == "__main__":
    main()
