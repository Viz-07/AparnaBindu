"""
Split helpers for the Kolam benchmark (numpy / scikit-learn only).

Outer split : StratifiedKFold (or StratifiedGroupKFold when duplicate groups are known)
              -> the held-out fold is used ONLY for the final reported metrics.
Inner split : carved out of each outer-training portion -> used ONLY for early stopping
              and checkpoint selection.
"""
import hashlib
import json
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, StratifiedShuffleSplit


def dataset_fingerprint(rel_paths: List[str]) -> str:
    """Hash of the sorted relative file list. Detects a changed/reordered dataset on resume."""
    h = hashlib.md5()
    for p in rel_paths:
        h.update(p.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:12]


def groups_fingerprint(groups_json: Optional[str]) -> Optional[str]:
    """SHA-256 of the groups file *contents* (not its path).

    The checkpoint must depend on the actual duplicate grouping, not on where the file
    happens to live: two runs that point at different files with the same name, or at the
    same file after it was regenerated, are NOT comparable and must not silently resume.
    """
    if not groups_json:
        return None
    return hashlib.sha256(Path(groups_json).read_bytes()).hexdigest()


def load_groups(groups_json: Optional[str], rel_paths: List[str]) -> Optional[np.ndarray]:
    """Map every image to a duplicate-group id (written by kolam_pipeline.duplicates.check_duplicates)."""
    if not groups_json:
        return None
    mapping = json.loads(Path(groups_json).read_text(encoding="utf-8"))
    groups, next_id, missing = [], 10_000_000, 0
    for p in rel_paths:
        if p in mapping:
            groups.append(int(mapping[p]))
        else:
            groups.append(next_id)
            next_id += 1
            missing += 1
    if missing:
        print(f"[!] {missing} images were not in {groups_json}; treated as their own group.")
    return np.array(groups)


def make_outer_splits(targets: np.ndarray, n_folds: int, seed: int,
                      groups: Optional[np.ndarray] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
    X = np.zeros(len(targets))
    if groups is not None:
        skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(skf.split(X, targets, groups))
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(X, targets))


def make_inner_split(train_idx: np.ndarray, targets: np.ndarray, val_frac: float, seed: int,
                     groups: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Split an outer-training index set into (fit_idx, inner_val_idx)."""
    y = targets[train_idx]
    X = np.zeros(len(train_idx))
    if groups is not None:
        n_splits = max(2, int(round(1.0 / val_frac)))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        fit_rel, val_rel = next(sgkf.split(X, y, groups[train_idx]))
    else:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        fit_rel, val_rel = next(sss.split(X, y))
    return train_idx[fit_rel], train_idx[val_rel]
