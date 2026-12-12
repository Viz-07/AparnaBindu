"""
Near-duplicate finder for the Kolam dataset (numpy + Pillow only; no GPU needed).

Why: scraped images often contain re-uploads, resized copies and mirrored copies.  If a copy
lands in train and its twin in the test fold, accuracy is inflated and model comparisons
become meaningless.  This script:
  1. clusters near-identical images (cosine similarity of 32x32 grayscale thumbnails,
     also against horizontally flipped thumbnails),
  2. reports clusters that span several classes (label conflicts) or several of your
     original train/val/test folders (leakage in the current split),
  3. writes duplicate_groups.json, which kfold_benchmark can use via --groups_json to keep
     every cluster inside a single fold.

Run:   python -m kolam_pipeline.duplicates.check_duplicates --data_dir kolam_folders --out_dir <dir>
Then LOOK at duplicate_clusters.csv - the threshold is a heuristic, and thin-line drawings on
blank backgrounds can look alike at 32x32.  Raise --min_sim if distinct kolams are grouped.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

VALID = {".jpg", ".jpeg", ".png", ".bmp"}
SPLITS = {"train", "val", "test"}


def collect(data_dir: Path):
    items = []  # (rel_path, class_name, split or "")
    top = [d for d in sorted(data_dir.iterdir()) if d.is_dir()]
    if any(d.name in SPLITS for d in top):
        for sp in top:
            if sp.name not in SPLITS:
                continue
            for c in sorted(d for d in sp.iterdir() if d.is_dir()):
                for f in sorted(c.iterdir()):
                    if f.suffix.lower() in VALID:
                        items.append((f.relative_to(data_dir).as_posix(), c.name, sp.name))
    else:
        for c in top:
            for f in sorted(c.iterdir()):
                if f.suffix.lower() in VALID:
                    items.append((f.relative_to(data_dir).as_posix(), c.name, ""))
    return items


def thumb(path: Path, size: int = 32) -> np.ndarray:
    with Image.open(path) as im:
        im.draft("L", (size * 4, size * 4))  # cheap JPEG/WebP downscale before full decode
        g = im.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(g, dtype=np.float32)


def normalise(t: np.ndarray) -> np.ndarray:
    v = t.reshape(len(t), -1)
    v = v - v.mean(axis=1, keepdims=True)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.maximum(n, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--min_sim", type=float, default=0.98, help="Cosine similarity above which two images are grouped")
    ap.add_argument("--out_dir", default=".")
    args = ap.parse_args()

    root = Path(args.data_dir)
    items = collect(root)
    n = len(items)
    print(f"[*] Hashing {n} images ...")
    thumbs = [None] * n
    with ThreadPoolExecutor(max_workers=16) as ex:
        futures = {ex.submit(thumb, root / p): i for i, (p, _, _) in enumerate(items)}
        done = 0
        for fut in as_completed(futures):
            thumbs[futures[fut]] = fut.result()
            done += 1
            if done % 250 == 0 or done == n:
                print(f"    hashed {done}/{n}", flush=True)
    thumbs = np.stack(thumbs)
    X = normalise(thumbs)
    Xf = normalise(thumbs[:, :, ::-1])  # mirrored copies

    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = 0
    for i in range(0, n, 256):  # blocked to keep memory small
        S = np.maximum(X[i:i + 256] @ X.T, X[i:i + 256] @ Xf.T)
        for r in range(S.shape[0]):
            gi = i + r
            for j in np.where(S[r] >= args.min_sim)[0]:
                if j > gi:
                    pairs += 1
                    ra, rb = find(gi), find(int(j))
                    if ra != rb:
                        parent[rb] = ra

    roots = {}
    for idx in range(n):
        roots.setdefault(find(idx), []).append(idx)
    clusters = [m for m in roots.values() if len(m) > 1]
    gid = {r: k for k, r in enumerate(roots)}

    mapping = {items[i][0]: gid[find(i)] for i in range(n)}
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "duplicate_groups.json").write_text(json.dumps(mapping), encoding="utf-8")

    n_in_clusters = sum(len(c) for c in clusters)
    cross_class = [c for c in clusters if len({items[i][1] for i in c}) > 1]
    cross_split = [c for c in clusters if len({items[i][2] for i in c}) > 1]
    print(f"\n[=] Similar pairs found       : {pairs}")
    print(f"[=] Clusters (size >= 2)       : {len(clusters)}  ({n_in_clusters} images, {100 * n_in_clusters / max(n, 1):.1f}% of dataset)")
    print(f"[=] Largest cluster            : {max((len(c) for c in clusters), default=0)} images")
    print(f"[=] Clusters spanning classes  : {len(cross_class)}   <- label conflicts or false matches; inspect these")
    if any(sp for _, _, sp in items):
        print(f"[=] Clusters spanning splits   : {len(cross_split)}   <- leakage between your train/val/test folders")

    with open(out_dir / "duplicate_clusters.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "size", "classes", "splits", "files"])
        for k, c in enumerate(sorted(clusters, key=len, reverse=True)):
            w.writerow([k, len(c), "|".join(sorted({items[i][1] for i in c})),
                        "|".join(sorted({items[i][2] for i in c})), " ; ".join(items[i][0] for i in c)])
    print(f"\n[+] Wrote {out_dir / 'duplicate_groups.json'} and {out_dir / 'duplicate_clusters.csv'}")
    print("    Re-run the benchmark with  --groups_json duplicate_groups.json  to keep each cluster inside one fold.")


if __name__ == "__main__":
    main()
