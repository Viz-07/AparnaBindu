"""Search Kaggle, Hugging Face Hub and Zenodo for kolam-family image datasets.

Writes reports/dataset_candidates.csv (one row per dataset: platform, id, title, licence, size, url, matched
term, n_image_files/sample of file types, auto_include, reason) and saves each candidate's raw API record in
reports/dataset_cards/discovery__*.json for citation.

auto_include = title/description matches a kolam-family term (non-ambiguous, or "kolam" with art context and
without pond/pool words) AND the dataset contains image files (or parquet with images).
build_sources.py turns auto-included rows into kaggle / huggingface / zenodo sources.

Run: python scripts/discover_datasets.py
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

from common import ROOT, ensure_dirs, load_yaml, safe_filename
from collect import kaggle_api, load_session, polite_get, user_agent, ZENODO_API

FAMILY = re.compile(
    r"\b(rangoli|rangolis|muggu|muggulu|rangavalli|pookalam|pookkalam|athapookalam|alpana|alpona|aripan|"
    r"mandana|chowk purana|sanjhi|aipan|jhoti|threshold art|floor art|sikku|pulli kolam|kolam design|kolam art|"
    r"kolam pattern|kolam image|kolams|kolam dataset|tamil kolam|kolam classification|kolam generation)\b|"
    r"கோலம|ரங்கோலி|ముగ్గు|ರಂಗೋಲಿ|പൂക്കളം|रंगोली|रांगोळी|আলপনা", re.I)
KOLAM_WORD = re.compile(r"\bkolam\b", re.I)
ART_CONTEXT = re.compile(r"(rangoli|tamil|india|pattern|design|art|dot|geometric|heritage|drawing|south asian|"
                         r"ritual|floor|pulli|sikku|motif)", re.I)
NOT_ART = re.compile(r"(kolam renang|kolam ikan|pond|swimming|pool|aquaculture|fish farm|lele|remote sensing|"
                     r"backdoor|satellite)", re.I)
IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")


def judge(text: str, ident: str = "") -> tuple[bool, str]:
    if NOT_ART.search(text) and not FAMILY.search(text):
        return False, "non-art context (pond/pool/remote-sensing/...)"
    if ident and re.search(r"kolam", ident, re.I):
        return True, "kolam in dataset id"
    if FAMILY.search(text):
        return True, f"family term: {FAMILY.search(text).group(0)}"
    if KOLAM_WORD.search(text) and ART_CONTEXT.search(text):
        return True, "kolam + art context"
    return False, "no family term"


def save_raw(kind: str, ident: str, obj) -> None:
    p = ROOT / "reports" / "dataset_cards" / f"discovery__{kind}__{safe_filename(ident)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def kaggle_candidates(terms: list[str]) -> list[dict]:
    out: dict[str, dict] = {}
    try:
        api = kaggle_api()
    except Exception as e:  # noqa: BLE001
        print("kaggle unavailable:", e)
        return []
    for term in terms:
        for page in (1, 2, 3):
            try:
                res = api.dataset_list(search=term, page=page) or []
            except Exception as e:  # noqa: BLE001
                print("kaggle search error", term, e)
                break
            for d in res:
                ref = getattr(d, "ref", "")
                if not ref or ref in out:
                    continue
                text = f"{getattr(d, 'title', '')} {getattr(d, 'subtitle', '')} {ref}"
                ok, why = judge(text, ref)
                out[ref] = {"platform": "kaggle", "id": ref, "title": getattr(d, "title", ""),
                            "licence": getattr(d, "license_name", ""), "bytes": getattr(d, "total_bytes", 0),
                            "url": f"https://www.kaggle.com/datasets/{ref}", "matched_term": term,
                            "text_match": ok, "reason": why,
                            "subtitle": getattr(d, "subtitle", ""), "updated": str(getattr(d, "last_updated", ""))}
            if len(res) < 20:
                break
    for ref, c in out.items():
        if not c["text_match"]:
            continue
        try:
            files = api.dataset_list_files(ref)
            names = [getattr(f, "name", "") for f in (getattr(files, "files", None) or files or [])]
        except Exception as e:  # noqa: BLE001
            names = []
            c["reason"] += f"; file list error {e}"
        exts = {Path(n).suffix.lower() for n in names}
        c["sample_files"] = " | ".join(names[:5])
        # the Kaggle listing is paged/truncated: a full first page means "look inside", not "no images"
        c["has_images"] = bool(exts & set(IMG_EXT)) or bool(exts & {".zip"}) or len(names) >= 20
        save_raw("kaggle", ref, c)
    return list(out.values())


def hf_candidates(terms: list[str]) -> list[dict]:
    from huggingface_hub import HfApi

    import os
    api = HfApi(token=os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN") or None)
    out: dict[str, dict] = {}
    for term in terms:
        try:
            res = list(api.list_datasets(search=term, limit=200, full=True))
        except Exception as e:  # noqa: BLE001
            print("hf search error", term, e)
            continue
        for d in res:
            rid = d.id
            if rid in out:
                continue
            cd = d.card_data.to_dict() if getattr(d, "card_data", None) else {}
            text = f"{rid} {' '.join(d.tags or [])} {json.dumps(cd)[:2000]} {getattr(d, 'description', '') or ''}"
            ok, why = judge(text, rid)
            lic = cd.get("license") or next((t.split(":", 1)[1] for t in (d.tags or []) if t.startswith("license:")), "")
            out[rid] = {"platform": "huggingface", "id": rid, "title": rid, "licence": lic,
                        "bytes": "", "url": f"https://huggingface.co/datasets/{rid}", "matched_term": term,
                        "text_match": ok, "reason": why, "updated": str(getattr(d, "last_modified", "")),
                        "subtitle": " ".join(t for t in (d.tags or []) if t.startswith(("task_categories", "modality")))}
    for rid, c in out.items():
        if not c["text_match"]:
            continue
        try:
            files = api.list_repo_files(rid, repo_type="dataset")
        except Exception as e:  # noqa: BLE001
            files, c["reason"] = [], c["reason"] + f"; files error {e}"
        c["sample_files"] = " | ".join(files[:5])
        c["n_files"] = len(files)
        c["has_images"] = any(f.lower().endswith(IMG_EXT + (".parquet", ".zip")) for f in files)
        save_raw("huggingface", rid, c)
    return list(out.values())


def zenodo_candidates(terms: list[str]) -> list[dict]:
    session = load_session()
    out: dict[str, dict] = {}
    for term in terms:
        try:
            r = polite_get(session, ZENODO_API, params={"q": term, "size": 25},
                           headers={"User-Agent": user_agent()}, timeout=60)
            r.raise_for_status()
            hits = (r.json().get("hits") or {}).get("hits", [])
        except Exception as e:  # noqa: BLE001
            print("zenodo error", term, e)
            continue
        for h in hits:
            rid = str(h.get("id"))
            if rid in out:
                continue
            md = h.get("metadata", {})
            text = f"{md.get('title', '')} {md.get('description', '')[:3000]} {' '.join(md.get('keywords', []) or [])}"
            ok, why = judge(text)
            files = h.get("files", []) or []
            names = [f.get("key", "") for f in files]
            lic = md.get("license") or {}
            out[rid] = {"platform": "zenodo", "id": rid, "title": md.get("title", ""),
                        "licence": lic.get("id") if isinstance(lic, dict) else lic,
                        "bytes": sum(int(f.get("size") or 0) for f in files),
                        "url": (h.get("links") or {}).get("self_html") or f"https://zenodo.org/records/{rid}",
                        "matched_term": term, "text_match": ok, "reason": why,
                        "resource_type": (md.get("resource_type") or {}).get("type", ""),
                        "sample_files": " | ".join(names[:5]),
                        "has_images": any(n.lower().endswith(IMG_EXT + (".zip", ".tar", ".tar.gz", ".tgz")) for n in names),
                        "updated": h.get("updated", ""), "doi": h.get("doi", "")}
            if ok:
                save_raw("zenodo", rid, h)
    return list(out.values())


def main() -> None:
    cfg = load_yaml(ROOT / "config" / "search_terms.yaml")
    terms = sorted({t["term"] for t in cfg.get("terms", [])} | {"kolam"})
    # dataset hubs have short titles: also search the single art-form words
    short = sorted({t["term"].split()[0] for t in cfg.get("terms", []) if t.get("lang") == "en"})
    allterms = sorted(set(terms) | set(short))
    rows = kaggle_candidates(allterms) + hf_candidates(allterms) + zenodo_candidates(allterms)
    for r in rows:
        r["auto_include"] = bool(r.get("text_match") and r.get("has_images"))
    rows.sort(key=lambda r: (-int(r["auto_include"]), r["platform"], str(r["id"])))
    out = ensure_dirs()["reports"] / "dataset_candidates.csv"
    fields = ["auto_include", "platform", "id", "title", "licence", "bytes", "url", "matched_term", "text_match",
              "has_images", "reason", "sample_files", "n_files", "resource_type", "doi", "subtitle", "updated"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    inc = [r for r in rows if r["auto_include"]]
    print(f"{len(rows)} datasets seen, {len(inc)} auto-included -> {out}")
    for r in inc:
        print(f"  {r['platform']:12} {str(r['id'])[:60]:60} {r['licence']!s:30} {r['bytes']}")


if __name__ == "__main__":
    main()
