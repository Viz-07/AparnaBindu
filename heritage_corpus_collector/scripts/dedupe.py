"""Exact + near-duplicate clustering for downloaded images (patched).

Nothing is ever deleted. Output:
  metadata/image_clusters.csv   one row per image: cluster_id, cluster_size, role (keep|member), match_type, score
  metadata/duplicates.csv       matched pairs (exact + perceptual), same layout as before
  reports/dedupe_report.json    counts, thresholds, nearest-neighbour distance histogram (use it to calibrate)

Near-duplicate rule (two stages):
  1. candidates: pHash (8x8 low-frequency DCT of a 32x32 greyscale) AND aHash (8x8 block mean) both within
     tau_p / tau_a for ANY of the 8 flips/rotations;
  2. verification: normalised correlation of the 32x32 thumbnails (best matching flip/rotation) >= min_corr.
Hashes alone gave ~0.5-30% false pairs on exactly symmetric synthetic line patterns (which would chain into giant
clusters under union-find); the verification step removed them in that test. Clusters = connected components, so
use `cluster_id` as the group key for train/val/test splits. Not handled: crops, shifts, perspective changes.
Defaults are starting points validated only on synthetic patterns: review sample pairs on real data.
Cost is O(N^2) vectorised; fine up to ~20k images, use LSH or embeddings beyond that.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import ROOT, ensure_dirs, now_iso

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
SIZE = 32
_K = np.arange(SIZE)
_DCT = np.cos(np.pi * (2 * _K[None, :] + 1) * _K[:, None] / (2 * SIZE))
_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "BILINEAR")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gray(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        try:
            im.draft("L", (SIZE * 4, SIZE * 4))  # cheap JPEG downscale
        except Exception:
            pass
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            bg.alpha_composite(rgba)  # transparent line-art -> white background, not black
            im = bg
        g = im.convert("L").resize((SIZE, SIZE), _RESAMPLE)
    return np.asarray(g, dtype=np.float64)


def _pack64(bits: np.ndarray) -> np.uint64:
    b = np.zeros(64, dtype=np.uint8)
    b[: len(bits)] = bits
    return np.packbits(b).view(">u8")[0].astype(np.uint64)


def variants(a: np.ndarray):
    for flip in (False, True):
        base = a[:, ::-1] if flip else a
        for k in range(4):
            yield np.rot90(base, k)


def hashes(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P, A = [], []
    for v in variants(a):
        low = (_DCT @ v @ _DCT.T)[:8, :8].flatten()[1:]
        # dead-band: exactly symmetric line art has many coefficients that are ~0 up to float noise;
        # without it their bits are decided by rounding noise and rotated copies would not match
        eps = 1e-6 * (np.abs(low).max() + 1e-9)
        P.append(_pack64(low > np.median(low) + eps))
        b = v.reshape(8, SIZE // 8, 8, SIZE // 8).mean(axis=(1, 3))
        A.append(_pack64((b > b.mean() + 1e-6).flatten()))
    return np.array(P, dtype=np.uint64), np.array(A, dtype=np.uint64)


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if d == 0.0:
        return 1.0 if np.allclose(a, b) else 0.0
    return float((a * b).sum() / d)


def popcount(x: np.ndarray) -> np.ndarray:
    return _POP[x.view(np.uint8)].reshape(x.shape + (8,)).sum(axis=-1)


class DSU:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def run(raw_dir: Path, exact_only: bool, tau_p: int, tau_a: int, min_corr: float) -> dict:
    dirs = ensure_dirs()
    files = sorted(p for p in raw_dir.rglob("*") if p.suffix.lower() in EXTS and "_kaggle_tmp" not in p.parts)
    shas = [sha256_file(p) for p in files]

    # ---- exact groups: representative = first file in sorted order
    rep_of: dict[str, int] = {}
    exact_pairs: list[dict] = []
    for i, h in enumerate(shas):
        if h in rep_of:
            exact_pairs.append({"type": "exact", "kept": str(files[rep_of[h]].relative_to(ROOT)),
                                "duplicate": str(files[i].relative_to(ROOT)), "hash": h, "score": 0})
        else:
            rep_of[h] = i
    reps = sorted(rep_of.values())
    n = len(reps)
    dsu = DSU(len(files))
    for i, h in enumerate(shas):
        dsu.union(rep_of[h], i)

    perceptual_pairs: list[dict] = []
    unreadable: list[str] = []
    nn_hist = np.zeros(65, dtype=int)
    areas = {}
    if not exact_only and n > 1:
        P = np.zeros((n, 8), dtype=np.uint64)
        A = np.zeros((n, 8), dtype=np.uint64)
        T = np.zeros((n, SIZE, SIZE), dtype=np.float32)
        ok = np.ones(n, dtype=bool)
        for k, idx in enumerate(reps):
            try:
                g = load_gray(files[idx])
                T[k] = g
                P[k], A[k] = hashes(g)
            except Exception as e:  # noqa: BLE001
                ok[k] = False
                unreadable.append(f"{files[idx].relative_to(ROOT)}: {type(e).__name__}")
        nn = np.full(n, 64)
        for i in range(n):
            if not ok[i] or i == n - 1:
                continue
            pd_ = popcount(P[i, 0] ^ P[i + 1:])        # (m, 8 variants)
            ad_ = popcount(A[i, 0] ^ A[i + 1:])
            pbest = pd_.min(axis=1)
            nn[i] = min(nn[i], int(pbest.min(initial=64)))
            nn[i + 1:] = np.minimum(nn[i + 1:], pbest)
            hit = (pd_ <= tau_p) & (ad_ <= tau_a) & ok[i + 1:, None]
            for j in np.nonzero(hit.any(axis=1))[0]:
                jj = i + 1 + int(j)
                vlist = list(variants(T[jj]))
                best_corr, best_v = -1.0, -1
                for v in np.nonzero(hit[j])[0]:
                    c = ncc(T[i], vlist[int(v)])
                    if c > best_corr:
                        best_corr, best_v = c, int(v)
                if best_corr < min_corr:
                    continue
                dsu.union(reps[i], reps[jj])
                perceptual_pairs.append({"type": "perceptual", "kept": str(files[reps[i]].relative_to(ROOT)),
                                        "duplicate": str(files[reps[jj]].relative_to(ROOT)), "hash": "",
                                        "score": int(pd_[j, best_v]), "corr": round(best_corr, 4)})
        for v in nn[ok]:
            nn_hist[int(v)] += 1

    # ---- clusters over ALL files
    roots = [dsu.find(i) for i in range(len(files))]
    members: dict[int, list[int]] = {}
    for i, r in enumerate(roots):
        members.setdefault(r, []).append(i)

    def area(i: int) -> int:
        if i not in areas:
            try:
                with Image.open(files[i]) as im:
                    areas[i] = im.width * im.height
            except Exception:
                areas[i] = 0
        return areas[i]

    order = sorted(members.values(), key=lambda m: (-len(m), m[0]))
    exact_dup_files = {Path(d["duplicate"]).as_posix() for d in exact_pairs}
    pair_score = {}
    for d in perceptual_pairs:
        pair_score[d["duplicate"]] = d["score"]
    cluster_rows = []
    for cid, m in enumerate(order, start=1):
        keep = min(m, key=lambda i: (-area(i), str(files[i])))
        for i in m:
            rel = str(files[i].relative_to(ROOT))
            if len(m) == 1:
                mt = "none"
            elif rel in exact_dup_files:
                mt = "exact"
            elif i == keep:
                mt = "keep"
            else:
                mt = "perceptual"
            cluster_rows.append({"image_path": rel, "image_id": files[i].stem, "sha256": shas[i],
                                 "source": files[i].parent.name, "cluster_id": cid, "cluster_size": len(m),
                                 "role": "keep" if i == keep else "member", "match_type": mt,
                                 "score": pair_score.get(rel, "")})

    meta = dirs["metadata"]
    with (meta / "image_clusters.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "image_id", "sha256", "source", "cluster_id",
                                          "cluster_size", "role", "match_type", "score"])
        w.writeheader()
        w.writerows(cluster_rows)
    pairs = exact_pairs + perceptual_pairs
    if pairs:
        with (meta / "duplicates.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["type", "kept", "duplicate", "hash", "score", "corr"], restval="")
            w.writeheader()
            w.writerows(pairs)
    multi = [m for m in order if len(m) > 1]
    report = {
        "time": now_iso(),
        "files": len(files),
        "unique_by_sha256": n,
        "exact_duplicate_files": len(exact_pairs),
        "perceptual_pairs": len(perceptual_pairs),
        "clusters": len(order),
        "clusters_with_more_than_one_file": len(multi),
        "files_in_multi_file_clusters": sum(len(m) for m in multi),
        "largest_cluster": max((len(m) for m in order), default=0),
        "tau_p": tau_p, "tau_a": tau_a, "min_corr": min_corr, "exact_only": exact_only,
        "unreadable": unreadable,
        "nn_histogram_phash_best_variant": {str(k): int(v) for k, v in enumerate(nn_hist) if v},
        "note": "thresholds are unvalidated defaults; inspect nn_histogram and sample pairs before relying on them",
    }
    (dirs["reports"] / "dedupe_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "nn_histogram_phash_best_variant"}, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--exact-only", action="store_true")
    ap.add_argument("--tau-p", type=int, default=None, help="max pHash Hamming distance (default 8)")
    ap.add_argument("--tau-a", type=int, default=14, help="max aHash Hamming distance (default 14)")
    ap.add_argument("--min-corr", type=float, default=0.9, help="min thumbnail correlation to confirm a pair")
    ap.add_argument("--threshold", type=int, default=None, help="legacy alias for --tau-p")
    args = ap.parse_args()
    tau_p = args.tau_p if args.tau_p is not None else (args.threshold if args.threshold is not None else 8)
    run(ROOT / args.raw_dir, args.exact_only, tau_p, args.tau_a, args.min_corr)


if __name__ == "__main__":
    main()
