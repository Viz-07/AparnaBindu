"""Mine frequent terms from all collected text to test whether the L1-L7 label schema covers them.

Text per unique image = union over its sightings of: title(s), description, tags, platform tags,
Commons categories, Wikidata 'depicts' labels (8+ languages), search terms, dataset folder names.
Counting is per UNIQUE image (copies do not inflate counts) and per source.

Outputs (reports/):
  term_frequency.csv    term, n_gram, script, n_images, n_sources, mapped (level/value | partial:... | UNMAPPED),
                        example image ids + source pages
  unmapped_terms.csv    frequent terms NOT covered by config/taxonomy_keywords.yaml, most frequent first,
                        with a suggested level from co-occurrence (lift) with terms that ARE mapped
  term_cooccurrence.csv pairs of label-hint values across different levels (count, lift) - e.g. margazhi x pulli
Run: python scripts/term_mining.py [--min-images 3] [--top 1000]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from label_hints import HintMatcher, norm

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
ROOT = Path(__file__).resolve().parents[1]

FIELDS = ("all_titles", "title", "description", "tags", "platform_tags", "commons_categories",
          "search_terms", "search_term")   # depicts handled separately: one label per Wikidata id
SPLIT_UNITS = re.compile(r"\s\|\s")
TOKEN_SPLIT = re.compile(r"[\s\.,;:!\?\(\)\[\]\{\}\"'“”‘’/\\|_\-–—#@&\*\+=<>~`«»…·•°%$]+")
MAINTENANCE = re.compile(
    r"(cc[- ]by|cc[- ]zero|cc0|gfdl|license|licence|self[- ]published|taken with|uploaded (with|by|via|from)|"
    r"media (missing|needing)|pages with|files with|files by|photos by|photographs by|quality image|valued image|"
    r"featured picture|^pd[- ]|public domain|attribution|license migration|flickr|panoramio|exif|uploaded|"
    r"with location|location not|unidentified|user:|commons|wikimedia|wikipedia|wiki loves|supported by|"
    r"translation possible|images from|incomplete|assessed|geocoded|metadata|retouched|scanned|cropped)", re.I)
STOP = set("""
a an the of and or in on at to for from by with without into onto over under near via as is are was were be been
this that these those it its it's his her their our your my we you they he she i me us them
image images photo photos picture pictures pic pics img jpg jpeg png gif webp tif tiff file files dsc dscn imgp
p1 cimg pxl dji wa view views closeup close up front side top left right new old big small large one two three
day days year years copy version final edit edited sample test train validation val data dataset output
rf jpeg_jpg download untitled no not very more most also any all some other others another
during featuring featured showing shows show shown characterized formed depicting depiction depicts photorealistic
made making using used based set like around within against along each every while where which who whose
taken captured photographed picture uploaded photo created own work
de la le les el en et du des der die das und von van il di da do dos das à
yang dan di ke dari untuk dengan ini itu atau pada
""".split())
# year / numeric-ish tokens, camera codes, hashes
NOISE_TOKEN = re.compile(r"^(\d+|\d+[a-z]{0,3}|[a-z]?\d{3,}[a-z0-9]*|[0-9a-f]{8,}|x\d+|\d+x\d*|[a-z])$")


def script_of(text: str) -> str:
    ranges = [("ta", 0x0B80, 0x0BFF), ("te", 0x0C00, 0x0C7F), ("kn", 0x0C80, 0x0CFF), ("ml", 0x0D00, 0x0D7F),
              ("bn", 0x0980, 0x09FF), ("deva", 0x0900, 0x097F), ("gu", 0x0A80, 0x0AFF), ("pa", 0x0A00, 0x0A7F),
              ("or", 0x0B00, 0x0B7F), ("cyrl", 0x0400, 0x04FF)]
    for ch in text:
        o = ord(ch)
        for name, lo, hi in ranges:
            if lo <= o <= hi:
                return name
    return "latin"


def depicts_units(row: dict) -> list[str]:
    """Wikidata 'depicts' as one unit per Q-id (English label, else any) so 11 translations count once."""
    try:
        dep = json.loads(row.get("extra") or "{}").get("depicts_full") or []
    except Exception:
        dep = []
    out = []
    for d in dep:
        labels = d.get("labels") or {}
        lab = labels.get("en") or next(iter(labels.values()), "") or d.get("qid", "")
        if lab:
            out.append(norm(lab))
    return out


def units_of(row: dict) -> list[str]:
    out = depicts_units(row)
    for f in FIELDS:
        for u in SPLIT_UNITS.split(str(row.get(f, "") or "")):
            u = u.strip()
            if not u or MAINTENANCE.search(u):
                continue
            u = re.sub(r"^(file|category):", "", u, flags=re.I)
            u = re.sub(r"\.(jpe?g|png|gif|webp|tiff?)$", "", u, flags=re.I)
            out.append(norm(u))
    return out


def ngrams(unit: str, nmax: int = 3) -> set[str]:
    toks = [t for t in TOKEN_SPLIT.split(unicodedata.normalize("NFC", unit)) if t]
    toks = [t for t in toks if not NOISE_TOKEN.match(t)]
    grams = set()
    for n in range(1, nmax + 1):
        for i in range(len(toks) - n + 1):
            g = toks[i:i + n]
            if g[0] in STOP or g[-1] in STOP or all(t in STOP for t in g):
                continue
            if n == 1 and len(g[0]) < 3 and g[0].isascii():
                continue
            grams.add(" ".join(g))
    return grams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-images", type=int, default=3)
    ap.add_argument("--top", type=int, default=1500, help="rows kept in unmapped_terms.csv")
    args = ap.parse_args()
    hm = HintMatcher(ROOT / "config" / "taxonomy_keywords.yaml")
    kw_map = hm.all_keywords()
    import yaml
    ctx = {norm(t) for t in (yaml.safe_load((ROOT / "config" / "taxonomy_keywords.yaml").read_text(encoding="utf-8"))
                             or {}).get("context_terms", [])}
    with (ROOT / "metadata" / "master_metadata.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    sources_of: dict[str, set] = defaultdict(set)
    contrib_of: dict[str, set] = defaultdict(set)   # who wrote the text: uploader/artist, else dataset, else source
    sp = ROOT / "metadata" / "sightings.csv"
    if sp.exists():
        with sp.open(newline="", encoding="utf-8") as f:
            for s in csv.DictReader(f):
                cid = s.get("canonical_image_id", "")
                sources_of[cid].add(s.get("source", ""))
                contrib_of[cid].add((s.get("uploader") or s.get("artist") or s.get("dataset_id") or s.get("source", "")).lower())

    term_imgs: dict[str, set] = defaultdict(set)
    term_srcs: dict[str, set] = defaultdict(set)
    term_contrib: dict[str, set] = defaultdict(set)
    img_hints: dict[str, dict] = {}
    page_of = {}
    for r in rows:
        iid = r["image_id"]
        page_of[iid] = r.get("source_page", "")
        srcs = sources_of.get(iid) or {r.get("source", "")}
        grams = set()
        for u in units_of(r):
            grams |= ngrams(u)
        contribs = contrib_of.get(iid) or {(r.get("uploader") or r.get("artist") or r.get("source", "")).lower()}
        for g in grams:
            term_imgs[g].add(iid)
            term_srcs[g] |= srcs
            term_contrib[g] |= contribs
        try:
            img_hints[iid] = json.loads(r.get("label_hints") or "{}") or hm.hints(r)
        except Exception:
            img_hints[iid] = hm.hints(r)

    n_img = max(1, len(rows))
    # base rates of each mapped level among all images (for lift)
    level_imgs: dict[str, set] = defaultdict(set)
    value_imgs: dict[str, set] = defaultdict(set)
    for iid, h in img_hints.items():
        for level, values in h.items():
            level_imgs[level].add(iid)
            for v in values:
                value_imgs[f"{level}/{v}"].add(iid)

    def mapping(term: str) -> str:
        if term in ctx:
            return "CONTEXT"
        if term in kw_map:
            lv, val = kw_map[term]
            return f"{lv}/{val}"
        parts = [f"{lv}/{val}" for k, (lv, val) in kw_map.items()
                 if (k.isascii() and re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", term))
                 or (not k.isascii() and k in term)]
        return ("partial:" + ";".join(sorted(set(parts))[:3])) if parts else "UNMAPPED"

    terms = [t for t, s in term_imgs.items() if len(s) >= args.min_images]
    terms.sort(key=lambda t: (-len(term_imgs[t]), t))
    freq_rows = []
    for t in terms:
        imgs = term_imgs[t]
        ex = sorted(imgs)[:5]
        freq_rows.append({"term": t, "n_gram": len(t.split()), "script": script_of(t), "n_images": len(imgs),
                          "n_sources": len(term_srcs[t]), "n_contributors": len(term_contrib[t]), "mapped": mapping(t),
                          "example_image_ids": " | ".join(ex),
                          "example_pages": " | ".join(page_of.get(i, "") for i in ex[:3])})
    out = ROOT / "reports"
    with (out / "term_frequency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(freq_rows[0].keys()) if freq_rows else ["term"])
        w.writeheader()
        w.writerows(freq_rows)

    # unmapped, without near-redundant sub-grams (a longer gram covering >= 80% of the same images)
    unm = [r for r in freq_rows if r["mapped"] == "UNMAPPED"]
    unm_terms = {r["term"] for r in unm}
    keep = []
    for r in unm:
        t = r["term"]
        covered = any(len(term_imgs[o]) >= 0.8 * r["n_images"] and f" {t} " in f" {o} " and o != t
                      for o in unm_terms if len(o) > len(t))
        if covered:
            continue
        imgs = term_imgs[t]
        best, best_lift, best_n = "", 0.0, 0
        for level, limgs in level_imgs.items():
            k = len(imgs & limgs)
            if k < 3:
                continue
            lift = (k / len(imgs)) / (len(limgs) / n_img)
            if lift > best_lift:
                best, best_lift, best_n = level, lift, k
        top_val = ""
        if best:
            vc = Counter(v for i in imgs for v in img_hints.get(i, {}).get(best, []))
            top_val = ", ".join(f"{v}({c})" for v, c in vc.most_common(3))
        keep.append(dict(r, suggested_level=best, suggestion_lift=round(best_lift, 2), cooccur_n=best_n,
                         cooccurring_values=top_val, decision=""))
    # one uploader's boilerplate caption is not evidence of a common term: rank by distinct contributors
    keep.sort(key=lambda r: (-min(r["n_contributors"], 5), -r["n_images"], r["term"]))
    keep = keep[:args.top]
    with (out / "unmapped_terms.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["term", "n_images", "n_sources", "n_contributors", "script", "n_gram", "suggested_level", "suggestion_lift",
                  "cooccur_n", "cooccurring_values", "decision", "example_image_ids", "example_pages"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(keep)

    # cross-level co-occurrence of hint values
    pair_n: Counter = Counter()
    for iid, h in img_hints.items():
        vals = sorted(f"{lv}/{v}" for lv, vs in h.items() for v in vs)
        for a, b in combinations(vals, 2):
            if a.split("/")[0] != b.split("/")[0]:
                pair_n[(a, b)] += 1
    with (out / "term_cooccurrence.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["value_a", "value_b", "n_images", "lift", "n_a", "n_b"])
        for (a, b), k in pair_n.most_common():
            if k < 3:
                break
            na, nb = len(value_imgs[a]), len(value_imgs[b])
            w.writerow([a, b, k, round(k * n_img / (na * nb), 2) if na and nb else "", na, nb])

    n_map = sum(1 for r in freq_rows if r["mapped"] != "UNMAPPED")
    print(f"{len(rows)} images, {len(freq_rows)} terms with >= {args.min_images} images "
          f"({n_map} mapped/partial, {len(unm)} unmapped; {len(keep)} after redundancy filter)")
    for r in keep[:40]:
        print(f"  {r['n_images']:5d} img {r['n_contributors']:4d} who  {r['term'][:40]:40} -> {r['suggested_level'] or '-'}"
              f" {r['cooccurring_values'][:50]}")


if __name__ == "__main__":
    main()
