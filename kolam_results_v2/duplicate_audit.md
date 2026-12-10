# Duplicate / label audit (Point 1)

Scope: the 9 class-spanning clusters reported by `check_duplicates.py` (25 images), plus a
check that the fix does not damage ordinary same-class duplicate detection.

Artifacts in this folder:

| File | Meaning |
| :--- | :--- |
| `duplicate_groups.json` | **Regenerated** grouping used by `kfold_benchmark.py --groups_json` |
| `duplicate_groups.pre_audit.json` | The raw `check_duplicates.py` output (backup, reproducible) |
| `duplicate_clusters.csv` | Raw cluster report from `check_duplicates.py` (unchanged) |
| `duplicate_label_conflicts.csv` | The clusters that survived the audit = real label conflicts |

## Method

`check_duplicates.py` clusters by **single linkage** (transitive union) at cosine `--min_sim 0.98`
on mean-centred 32×32 grayscale thumbnails (mirror-aware). Single linkage lets thin line-art on
blank backgrounds chain together (A~B~C~D) even when A and D are different motifs. Raising the
global threshold is *not* safe here: genuine re-uploads with a watermark/extra crop sit as low as
**0.981** (e.g. `elephant_white_balck_ganesh.jpg` vs `elephant_white_brown_ganesh_.jpg`), so a
global bump to 0.99 would silently drop true duplicates and re-introduce train/test leakage.

`duplicate_audit.py` therefore keeps the conservative 0.98 grouping for every **single-class**
cluster and re-clusters only the **class-spanning** ones at a stricter `--strict_sim 0.995`.
Genuine cross-class duplicates (sim ≥ 0.9996) stay grouped; weakly chained images are released as
singletons. Each of the 9 clusters was inspected visually (contact sheets).

## Summary

| | Raw (0.98) | After audit |
| :--- | :---: | :---: |
| Clusters (size ≥ 2) | 125 | 125 |
| Images inside clusters | 268 | 263 |
| Largest cluster | 6 | 4 |
| **Class-spanning clusters** | **9** | **7** |
| Class-spanning images | 25 | 16 |

Only 5 images changed group membership (all released to singleton) — the rest of the mapping is
byte-identical.

## Verdicts for the 9 cross-class clusters

| # | Classes | Size | Verdict | Action |
| :-- | :--- | :---: | :--- | :--- |
| 0 | elephant\|fish\|flower\|peacock | 6 | elephant pair is a **true same-class duplicate**; the other 4 are **false matches** chained in (sim 0.974–0.985) | elephant pair kept together; 4 images released |
| 1 | creeper\|footprint | 4 | **True duplicate** — one photo filed under creeper *and* footprint (sim ≈ 1.0) | kept grouped → label conflict |
| 2 | butterfly\|cow | 3 | cow pair is a **true same-class duplicate**; butterfly is a **false match** (0.985) | cow pair kept together; butterfly released |
| 24 | cow\|footprint | 2 | **True duplicate** (two feet + swastika in an orange disc) | label conflict |
| 28 | creeper\|footprint | 2 | **True duplicate** (vine on dark floor) | label conflict |
| 39 | creeper\|flower | 2 | **True duplicate** (flower rangoli on tiles) | label conflict |
| 40 | creeper\|loops | 2 | **True duplicate** (sikku loop pattern on black) | label conflict |
| 75 | flower\|geometric | 2 | **True duplicate** (circular swirl rangoli) | label conflict |
| 111 | kambi\|loops | 2 | **True duplicate** (blue sikkurangoli on wood) | label conflict |

Released as singletons (false matches):

- `butterfly/butterfly_symmetry_white_background_black.jpg` (was merged with two cows)
- `fish/fish_coloured_fin.jpg`, `fish/fish_geometric_kolam_0029.jpg`,
  `flower/kolam_0305.jpg`, `peacock/peacock_black_white_deepa.jpg` (was merged, via the elephant
  pair, into one 4-class blob)

## Label conflicts needing a human decision

The 7 surviving clusters are the *same image stored under two labels* — genuine dataset label
errors, not detector noise. Listing (see `duplicate_label_conflicts.csv` for machine form):

| Classes | Files | Suggested correct class* |
| :--- | :--- | :--- |
| cow\|footprint | `cow/cow_white_orange_feet_footprint_swastika.jpg` / `footprint/footprintrangoli_0071.jpg` | **footprint** |
| creeper\|footprint | `creeper/creeper_white_lotus_flower_red_fill_footprint.jpg` / `footprint/kolam_0049 (2).jpg` | **creeper** |
| creeper\|flower | `creeper/creeper_rangoli_0102.jpg` / `flower/kolam_0053.jpg` | **flower** |
| creeper\|loops | `creeper/creeper_red_pink_chain_interlocking_weave.jpg` / `loops/kolam_0017.jpg` | **loops** |
| creeper\|footprint (4 imgs) | `creeper/creeper_yellow_orange_cow_wheel_feet.jpg`, `creeper/kolam_0143 (2).jpg`, `footprint/kolam_0010 (2).jpg`, `footprint/kolam_0036.jpg` | ambiguous (creeper vs footprint) |
| flower\|geometric | `flower/kolam_0071 (2).jpg` / `geometric/footprintrangoli_0096.jpg` | ambiguous (flower vs geometric) |
| kambi\|loops | `kambi/sikkurangoli_0060.jpg` / `loops/kolam_0085.jpg` | ambiguous (loops/sikku strongly likely) |

\* Suggestions from visual inspection only; confirm before editing the dataset. Recommended fix:
keep **one** copy of each duplicate in its correct class and delete the other (or relabel it), so
the same image never carries two labels.

## Resolution applied (duplicates removed)

The 7 label-conflict clusters were resolved by keeping **one** copy and moving the 9 redundant
copies out of the dataset into a review folder (side-by-side contact sheets + `manifest.csv` for
manual verification; now archived under `_archive/duplicate_review/`). The dataset is now
**3190 images** and `duplicate_groups.json` was regenerated on it:

| | After audit (3199 imgs) | After removal (3190 imgs) |
| :--- | :---: | :---: |
| Clusters (size ≥ 2) | 125 | 118 |
| Images inside clusters | 263 | 247 |
| Largest cluster | 4 | 3 |
| **Class-spanning clusters** | **7** | **0** |
| Weak false matches released | 5 | 5 |

If any KEPT/removed choice is revised after review, re-run the two commands below and
`duplicate_groups.json` is regenerated.


## Reproduce

```bash
python check_duplicates.py --data_dir kolam_folders --out_dir kolam_results_v2
python duplicate_audit.py  --data_dir kolam_folders \
    --raw_groups_json kolam_results_v2/duplicate_groups.json \
    --out_dir kolam_results_v2
```

Note: regenerating `duplicate_groups.json` changes the duplicate-aware folds, so any stored
benchmark produced with the previous grouping must be re-run into a **fresh** `--output_dir`
(the checkpoint does not hash the *contents* of the groups file).
