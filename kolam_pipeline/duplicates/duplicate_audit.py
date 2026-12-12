"""
Duplicate-group audit and regeneration (numpy + Pillow only; no GPU).

check_duplicates clusters near-identical images by *single-linkage* at --min_sim.  A low
threshold plus single linkage lets thin line-drawings on blank backgrounds chain together
(A~B~C~D) even though A and D are completely different motifs.  A high threshold, on the other
hand, loses genuine re-uploads that carry a watermark, an extra crop or a re-compression
(similarities as low as ~0.98).

This script implements the audit described in the project plan: it keeps the conservative
min_sim grouping for ordinary (single-class) clusters, but for any cluster that *spans classes*
(it mixes labels, so chaining is most damaging) it re-clusters the members at a stricter
similarity.  Genuine cross-class duplicates (the same photo uploaded under two labels, sim
>= ~0.9996) survive and stay grouped; the weak chained-in images are released as singletons.
Surviving cross-class clusters are the real *label conflicts* and are written to
duplicate_label_conflicts.csv for human adjudication.

Run:
  python -m kolam_pipeline.duplicates.duplicate_audit --data_dir kolam_folders \
      --raw_groups_json <dir>/duplicate_groups.json --out_dir <dir>
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from kolam_pipeline.duplicates.check_duplicates import collect, thumb, normalise  # same thumbnail metric


def cluster_members(n, sim_pairs, threshold):
    """Union-find connected components from an iterable of (i, j, sim)."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j, s in sim_pairs:
        if s >= threshold:
            ra, rb = find(i), find(j)
            if ra != rb:
                parent[rb] = ra
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--raw_groups_json", required=True, help="duplicate_groups.json from kolam_pipeline.duplicates.check_duplicates")
    ap.add_argument("--out_dir", default=".")
    ap.add_argument("--strict_sim", type=float, default=0.995,
                    help="Re-cluster threshold applied only to class-spanning clusters")
    args = ap.parse_args()

    root = Path(args.data_dir)
    items = collect(root)
    rel = [it[0] for it in items]
    cls = [it[1] for it in items]
    n = len(items)
    idx_of = {p: i for i, p in enumerate(rel)}

    print(f"[*] Re-hashing {n} images at 32x32 ...")
    thumbs = np.stack([thumb(root / p) for p in rel])
    X = normalise(thumbs)
    Xf = normalise(thumbs[:, :, ::-1])

    # Raw clusters: reconstruct from the mapping itself (the CSV cluster column is re-sorted by
    # size and does NOT equal the ids stored in duplicate_groups.json).
    mapping = {k: int(v) for k, v in
               json.loads(Path(args.raw_groups_json).read_text(encoding="utf-8")).items()}
    raw_by_gid = {}
    for p, g in mapping.items():
        raw_by_gid.setdefault(g, []).append(p)

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    next_id = max(mapping.values()) + 1
    split_count = 0
    freed = []

    for gid, files in raw_by_gid.items():
        classes = {cls[idx_of[p]] for p in files}
        if len(classes) <= 1:
            continue  # keep the conservative grouping untouched
        local = [idx_of[p] for p in files]
        sub = cluster_members(len(local), (
            (a, b, float(max(X[local[a]] @ X[local[b]], X[local[a]] @ Xf[local[b]])))
            for a in range(len(local)) for b in range(a + 1, len(local))
        ), args.strict_sim)
        sub.sort(key=len, reverse=True)
        # largest surviving sub-cluster keeps the original id; the rest get fresh ids
        for k, comp in enumerate(sub):
            new_gid = gid if k == 0 else next_id
            if k > 0:
                next_id += 1
            for c in comp:
                if new_gid != gid:
                    split_count += 1
                    freed.append((files[c], "|".join(sorted(classes))))
                mapping[files[c]] = new_gid

    out_groups = Path(args.out_dir) / "duplicate_groups.json"
    raw_path = Path(args.raw_groups_json)
    if raw_path.resolve() == out_groups.resolve():
        # In-place audit: keep the raw check_duplicates output for reproducibility.
        (Path(args.out_dir) / "duplicate_groups.pre_audit.json").write_text(
            raw_path.read_text(encoding="utf-8"), encoding="utf-8")
    out_groups.write_text(json.dumps(mapping), encoding="utf-8")

    # Recompute the final grouping to report surviving cross-class clusters
    final = {}
    for p, g in mapping.items():
        final.setdefault(g, []).append(p)
    conflicts = []
    for g, members in final.items():
        gclasses = {cls[idx_of[p]] for p in members}
        if len(gclasses) > 1 and len(members) > 1:
            local = [idx_of[p] for p in members]
            sims = [float(max(X[local[a]] @ X[local[b]], X[local[a]] @ Xf[local[b]]))
                    for a in range(len(local)) for b in range(a + 1, len(local))]
            conflicts.append((g, sorted(gclasses), members, min(sims)))
    conflicts.sort(key=lambda t: -len(t[2]))

    with open(Path(args.out_dir) / "duplicate_label_conflicts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "classes", "size", "min_pairwise_sim", "files"])
        for g, gclasses, members, minsim in conflicts:
            w.writerow([g, "|".join(gclasses), len(members), f"{minsim:.4f}", " ; ".join(members)])

    print(f"\n[=] Cross-class clusters after audit : {len(conflicts)}  "
          f"({sum(len(m) for _, _, m, _ in conflicts)} images) <- genuine label conflicts, human review")
    print(f"[=] Weak images released as singletons: {split_count}")
    for p, c in freed:
        print(f"      [{c}] {p}")


if __name__ == "__main__":
    main()
