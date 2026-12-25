"""Generate upgraded tables and figures for the Kolam journal submissions.

Outputs:
  paper/tables/supergroup_triage.csv
  paper/tables/supergroup_confusion_4x4.csv
  paper/tables/upgrade_summary_metrics.csv
  paper/tables/duplicate_audit_summary.csv
  paper/tables/oracle_headroom.csv
  paper/tables/mdd_paired_accuracy.csv
  paper/figures/fig_supergroup_triage.png
  paper/figures/fig_supergroup_confusion_4x4.png
  paper/figures/fig_duplicate_montage.png
  paper/figures/fig_dataset_examples_curated.png
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "_results_local" / "kolam_analysis"
MODELS_DIR = ANALYSIS / "models"
GROUPS_JSON = ANALYSIS / "duplicate_groups.json"
DIAG_CSV = ANALYSIS / "reports" / "diagnostics_metrics.csv"
DATA_ROOT = ROOT / "kolam_folders"

OUT_FIG = ROOT / "paper" / "figures"
OUT_TAB = ROOT / "paper" / "tables"
OUT_FIG.mkdir(parents=True, exist_ok=True)
OUT_TAB.mkdir(parents=True, exist_ok=True)

FOCUS8 = [
    "msstat_convnext",
    "dca_convnext",
    "gabor_convnext",
    "convnext_nano",
    "sym_convnext",
    "taxo_convnext",
    "convnext_tiny",
    "kolam_hybrid",
]

SHORT_LABEL = {
    "msstat_convnext": "msstat (M2)",
    "dca_convnext": "dca (M5)",
    "gabor_convnext": "gabor (M3)",
    "convnext_nano": "ConvNeXt-Nano",
    "sym_convnext": "sym (M1)",
    "taxo_convnext": "taxo (M4)",
    "convnext_tiny": "ConvNeXt-Tiny",
    "kolam_hybrid": "kolam_hybrid",
}

CLASSES = [
    "butterfly", "cow", "creeper", "elephant", "fish", "flower",
    "footprint", "geometric", "kambi", "loops", "om", "peacock",
]
SUPERGROUPS = {
    "animal": ["butterfly", "cow", "elephant", "fish", "peacock"],
    "floral": ["creeper", "flower"],
    "geometric": ["geometric", "kambi", "loops"],
    "symbol": ["footprint", "om"],
}
GROUP_ORDER = ["animal", "floral", "geometric", "symbol"]
CLASS_TO_GROUP = {c: g for g, cs in SUPERGROUPS.items() for c in cs}
GROUP_TO_IDX = {g: i for i, g in enumerate(GROUP_ORDER)}

# Clean publication rcParams
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def scan_dataset(data_root: Path):
    valid = {".jpg", ".jpeg", ".png", ".bmp"}
    subdirs = [d for d in sorted(data_root.iterdir()) if d.is_dir()]
    rel_paths, targets = [], []
    classes = sorted(d.name for d in subdirs)
    c2i = {c: i for i, c in enumerate(classes)}
    for c_dir in subdirs:
        for f in sorted(c_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid:
                rel_paths.append(f.relative_to(data_root).as_posix())
                targets.append(c2i[c_dir.name])
    return classes, np.array(targets), rel_paths


def load_model(name: str):
    mdir = MODELS_DIR / name
    files = sorted(mdir.glob("fold_*_data.npz"), key=lambda p: int(p.stem.split("_")[1]))
    labels, preds, probs, test_idx = [], [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        labels.append(d["labels"])
        preds.append(d["preds"])
        probs.append(d["probs"])
        test_idx.append(d["test_idx"])
    return (
        np.concatenate(labels),
        np.concatenate(preds),
        np.concatenate(probs),
        np.concatenate(test_idx),
    )


def global_acc_threshold(conf: np.ndarray, correct: np.ndarray, target: float = 0.95) -> float:
    """Smallest confidence threshold tau such that accuracy(conf >= tau) >= target."""
    order = np.argsort(-conf, kind="mergesort")
    c_sorted = correct[order].astype(float)
    cum_acc = np.cumsum(c_sorted) / np.arange(1, len(c_sorted) + 1)
    hits = np.where(cum_acc >= target)[0]
    if len(hits) == 0:
        return 1.01
    # Largest prefix achieving >= target accuracy
    last_idx = hits[-1]
    return float(conf[order[last_idx]])


def compute_supergroup_triage(models, y_groups):
    rows = []
    for m in FOCUS8:
        labels, preds, probs, _ = models[m]
        conf = probs.max(axis=1)
        correct = (preds == labels)
        tau = global_acc_threshold(conf, correct, target=0.95)
        accepted = conf >= tau
        global_acc = float(correct[accepted].mean() * 100) if accepted.any() else float("nan")
        global_cov = float(accepted.mean() * 100)
        for g in GROUP_ORDER:
            mask = (y_groups == g)
            n_g = int(mask.sum())
            acc_mask = mask & accepted
            n_acc = int(acc_mask.sum())
            acc_rate = (n_acc / n_g * 100) if n_g > 0 else float("nan")
            acc_of_accepted = (float(correct[acc_mask].mean() * 100) if n_acc > 0 else float("nan"))
            rows.append({
                "model": m,
                "tau_global_95": tau,
                "global_cov_pct": global_cov,
                "global_acc_accepted_pct": global_acc,
                "supergroup": g,
                "n_total": n_g,
                "n_accepted": n_acc,
                "acceptance_pct": acc_rate,
                "acc_of_accepted_pct": acc_of_accepted,
            })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TAB / "supergroup_triage.csv", index=False)
    return df


def plot_supergroup_triage(df: pd.DataFrame):
    """Two-panel heatmap: acceptance rate and reliability of accepted images.

    The panels use separate scales and colormaps because the metrics answer
    different questions: how many images pass the global threshold, and how
    accurate the accepted images are. Cells are annotated with all values.
    """
    show_models = ["sym_convnext", "msstat_convnext", "gabor_convnext",
                   "convnext_nano", "convnext_tiny"]
    row_labels = ["sym_convnext (M1)", "msstat_convnext (M2)",
                  "gabor_convnext (M3)", "convnext_nano",
                  "convnext_tiny (anchor)"]
    col_labels = [g.capitalize() for g in GROUP_ORDER]
    sub = df[df["model"].isin(show_models)]
    acc = (sub.pivot(index="model", columns="supergroup", values="acceptance_pct")
              .reindex(index=show_models, columns=GROUP_ORDER))
    rel = (sub.pivot(index="model", columns="supergroup", values="acc_of_accepted_pct")
              .reindex(index=show_models, columns=GROUP_ORDER))

    cmap_acc = plt.get_cmap("Blues")
    cmap_rel = plt.get_cmap("RdBu")
    norm_acc = Normalize(vmin=0.0, vmax=80.0)
    norm_rel = TwoSlopeNorm(vmin=80.0, vcenter=95.0, vmax=100.0)

    def ink(val, cmap, norm):
        r, g, b, _ = cmap(norm(val))
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        return "white" if lum < 0.52 else "#172533"

    fig = plt.figure(figsize=(7.5, 3.1), facecolor="white")
    axA = fig.add_axes([0.184, 0.175, 0.254, 0.665])
    caxA = fig.add_axes([0.448, 0.175, 0.016, 0.665])
    axB = fig.add_axes([0.580, 0.175, 0.254, 0.665])
    caxB = fig.add_axes([0.844, 0.175, 0.016, 0.665])

    def draw_heatmap(ax, mat, cmap, norm, title):
        im = ax.imshow(mat.values, cmap=cmap, norm=norm, aspect="auto",
                       interpolation="nearest")
        ax.set_xticks(np.arange(len(col_labels)))
        ax.set_xticklabels(col_labels, fontsize=7.0)
        ax.set_yticks(np.arange(len(row_labels)))
        ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(row_labels), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.3)
        ax.tick_params(which="both", length=0, pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title, loc="left", fontsize=9.0, fontweight="bold", pad=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = float(mat.iat[i, j])
                ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                        fontsize=7.8, color=ink(val, cmap, norm), zorder=3)
        return im

    imA = draw_heatmap(axA, acc, cmap_acc, norm_acc, "(a) Acceptance rate")
    imB = draw_heatmap(axB, rel, cmap_rel, norm_rel,
                       "(b) Reliability of accepted images")
    axA.set_yticklabels(row_labels, fontsize=7.6)
    axB.set_yticklabels([])

    cbA = fig.colorbar(imA, cax=caxA, ticks=[0, 20, 40, 60, 80])
    cbA.outline.set_linewidth(0.5)
    cbA.outline.set_edgecolor("#777777")
    cbA.ax.tick_params(labelsize=6.8, length=2.0, width=0.5, pad=2)
    cbA.set_label("Images accepted (%)", fontsize=7.2, labelpad=6)

    cbB = fig.colorbar(imB, cax=caxB, ticks=[80, 85, 90, 95, 100])
    cbB.outline.set_linewidth(0.5)
    cbB.outline.set_edgecolor("#777777")
    cbB.ax.tick_params(labelsize=6.8, length=2.0, width=0.5, pad=2)
    cbB.ax.set_yticklabels(["80", "85", "90", "95\ntarget", "100"], fontsize=6.8)
    for tick in cbB.ax.get_yticklabels():
        if tick.get_text().startswith("95"):
            tick.set_fontweight("bold")
    cbB.set_label("Accuracy of accepted images (%)", fontsize=7.2, labelpad=6)

    fig.savefig(OUT_FIG / "fig_supergroup_triage.png", dpi=300,
                facecolor="white")
    plt.close(fig)


def compute_supergroup_confusion(models):
    rows = []
    mats = {}
    for m in FOCUS8:
        labels, preds, _, _ = models[m]
        mat = np.zeros((4, 4), dtype=int)
        for y, p in zip(labels, preds):
            g_true = GROUP_TO_IDX[CLASS_TO_GROUP[CLASSES[y]]]
            g_pred = GROUP_TO_IDX[CLASS_TO_GROUP[CLASSES[p]]]
            mat[g_true, g_pred] += 1
        mats[m] = mat
        for i, gt in enumerate(GROUP_ORDER):
            row_sum = mat[i].sum()
            for j, gp in enumerate(GROUP_ORDER):
                rows.append({
                    "model": m,
                    "true_group": gt,
                    "pred_group": gp,
                    "count": int(mat[i, j]),
                    "row_pct": float(mat[i, j] / row_sum * 100) if row_sum else 0.0,
                })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TAB / "supergroup_confusion_4x4.csv", index=False)
    return mats


def plot_supergroup_confusion_4x4(mats):
    def norm(m):
        return m / m.sum(axis=1, keepdims=True) * 100.0

    panels = [
        ("ConvNeXt-Tiny (anchor)", norm(mats["convnext_tiny"]), mats["convnext_tiny"]),
        ("msstat_convnext (M2)", norm(mats["msstat_convnext"]), mats["msstat_convnext"]),
        ("Mean of 8 focus models", np.mean([norm(mats[k]) for k in FOCUS8], axis=0), None),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25), constrained_layout=True)
    cmap = plt.cm.Blues
    vmax = 100.0
    lbls = [g.capitalize() for g in GROUP_ORDER]

    for ax, (title, pct_mat, cnt_mat) in zip(axes, panels):
        im = ax.imshow(pct_mat, cmap=cmap, vmin=0, vmax=vmax, aspect="equal")
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(lbls, rotation=20, ha="right")
        ax.set_yticklabels(lbls)
        ax.set_title(title)
        ax.set_xlabel("Predicted supergroup")
        if ax is axes[0]:
            ax.set_ylabel("True supergroup")
        for i in range(4):
            for j in range(4):
                val = pct_mat[i, j]
                txt_color = "white" if val >= 55 else "#111111"
                if cnt_mat is not None:
                    label = f"{val:.1f}%\n({cnt_mat[i, j]})"
                else:
                    label = f"{val:.1f}%"
                ax.text(j, i, label, ha="center", va="center", color=txt_color, fontsize=7.6, fontweight="bold" if i != j and val >= 5.0 else "normal")

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
    cbar.set_label("Row-normalised rate (%)")
    fig.savefig(OUT_FIG / "fig_supergroup_confusion_4x4.png", dpi=260, bbox_inches="tight")
    plt.close(fig)


def compute_summary_upgrades(models, rel_paths, group_map):
    diag = pd.read_csv(DIAG_CSV).set_index("model")
    sel = pd.read_csv(ROOT / "paper" / "tables" / "selective_prediction.csv").set_index("model")

    # Cluster IDs aligned to dataset indices
    test_idx_ref = models["convnext_tiny"][3]
    cluster_ids = np.array([group_map[rel_paths[i]] for i in test_idx_ref])
    unique_clusters, inv = np.unique(cluster_ids, return_inverse=True)

    rows = []
    for m in FOCUS8:
        labels, preds, probs, _ = models[m]
        correct = (preds == labels).astype(float)
        conf = probs.max(axis=1)
        img_acc = float(correct.mean() * 100)
        # Cluster-weighted accuracy: mean accuracy within each cluster, then averaged over clusters
        cl_acc = np.array([correct[inv == cid].mean() for cid in range(len(unique_clusters))])
        cluster_w_acc = float(cl_acc.mean() * 100)
        conf_correct = float(conf[correct == 1].mean())
        conf_error = float(conf[correct == 0].mean())
        rows.append({
            "model": m,
            "img_acc_pct": round(img_acc, 2),
            "cluster_weighted_acc_pct": round(cluster_w_acc, 2),
            "delta_cluster_minus_img_pp": round(cluster_w_acc - img_acc, 2),
            "mean_conf_correct": round(conf_correct, 4),
            "mean_conf_error": round(conf_error, 4),
            "conf_gap_correct_minus_error": round(conf_correct - conf_error, 4),
            "ece": float(diag.loc[m, "ece"]),
            "mce": float(diag.loc[m, "mce"]),
            "brier": float(diag.loc[m, "brier"]),
            "top2_pct": float(diag.loc[m, "top2"]),
            "aurc": round(float(sel.loc[m, "aurc"]), 4),
            "cov_at_95_pct": round(float(sel.loc[m, "coverage@acc95"]), 2),
            "cov_at_90_pct": round(float(sel.loc[m, "coverage@acc90"]), 2),
        })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(OUT_TAB / "upgrade_summary_metrics.csv", index=False)

    # Oracle headroom (union of correct predictions)
    ordered_by_acc = sorted(FOCUS8, key=lambda m: -(models[m][1] == models[m][0]).mean())
    oracle_rows = []
    for k in [1, 2, 4, 6, 8]:
        subset = ordered_by_acc[:k]
        any_correct = np.zeros_like(models[subset[0]][0], dtype=bool)
        for m in subset:
            any_correct |= (models[m][1] == models[m][0])
        oracle_rows.append({
            "k_models": k,
            "models_included": ";".join(subset),
            "oracle_acc_pct": round(float(any_correct.mean() * 100), 2),
            "n_oracle_correct": int(any_correct.sum()),
            "n_total": int(len(any_correct)),
        })
    df_oracle = pd.DataFrame(oracle_rows)
    df_oracle.to_csv(OUT_TAB / "oracle_headroom.csv", index=False)

    # Minimum detectable difference (MDD) at 80% power, two-sided alpha=0.05 vs anchor
    anc_c = (models["convnext_tiny"][1] == models["convnext_tiny"][0]).astype(float)
    z_a = 1.959963984540054
    z_b = 0.8416212335729143
    n = len(anc_c)
    mdd_rows = []
    for m in FOCUS8:
        if m == "convnext_tiny":
            continue
        c = (models[m][1] == models[m][0]).astype(float)
        diff = c - anc_c
        discordant = int((diff != 0).sum())
        p_disc = discordant / n
        se = float(diff.std(ddof=1) / math.sqrt(n))
        mdd = (z_a + z_b) * se * 100.0
        obs = float(diff.mean() * 100.0)
        mdd_rows.append({
            "model_vs_anchor": m,
            "n": n,
            "n_discordant": discordant,
            "discordant_pct": round(p_disc * 100.0, 2),
            "obs_delta_acc_pp": round(obs, 2),
            "se_paired_pp": round(se * 100.0, 3),
            "mdd_80pct_power_alpha05_pp": round(mdd, 2),
        })
    df_mdd = pd.DataFrame(mdd_rows)
    df_mdd.to_csv(OUT_TAB / "mdd_paired_accuracy.csv", index=False)
    return df_sum, df_oracle, df_mdd


def audit_and_plot_duplicates(group_map):
    clusters = defaultdict(list)
    for rel, gid in group_map.items():
        clusters[gid].append(rel)
    multi = {gid: sorted(paths) for gid, paths in clusters.items() if len(paths) >= 2}
    cross_class = []
    for gid, paths in multi.items():
        cls_set = {p.split("/")[0] for p in paths}
        if len(cls_set) > 1:
            cross_class.append((gid, paths))

    pd.DataFrame([{
        "n_total_images": len(group_map),
        "n_clusters_ge2": len(multi),
        "n_images_in_clusters_ge2": sum(len(v) for v in multi.values()),
        "n_cross_class_clusters": len(cross_class),
    }]).to_csv(OUT_TAB / "duplicate_audit_summary.csv", index=False)

    # Pick 3 compelling clusters with existing images, preferring ones with distinct pixel sizes
    candidates = []
    for gid, paths in sorted(multi.items()):
        if len(paths) < 2:
            continue
        valid_paths = [p for p in paths if (DATA_ROOT / p).exists()]
        if len(valid_paths) < 2:
            continue
        sizes = []
        for p in valid_paths[:3]:
            try:
                with Image.open(DATA_ROOT / p) as im:
                    sizes.append(im.size)
            except Exception:
                sizes = []
                break
        if len(sizes) < 2:
            continue
        distinct_sizes = len(set(sizes))
        cls_name = valid_paths[0].split("/")[0]
        # Prefer varied classes and resized pairs
        candidates.append((distinct_sizes, len(valid_paths), cls_name, gid, valid_paths[:3], sizes))

    # Pick up to 3 distinct classes, prioritizing distinct_sizes > 1
    candidates.sort(key=lambda t: (-t[0], -t[1], t[3]))
    chosen = []
    used_cls = set()
    for c in candidates:
        if c[2] in used_cls:
            continue
        chosen.append(c)
        used_cls.add(c[2])
        if len(chosen) == 3:
            break

    n_rows = len(chosen)
    n_cols = max(len(c[4]) for c in chosen)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.35 * n_rows), constrained_layout=True)
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)
    for r, (ds, _, cls_name, gid, paths, sizes) in enumerate(chosen):
        for c in range(n_cols):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(paths):
                img = Image.open(DATA_ROOT / paths[c]).convert("RGB")
                ax.imshow(img)
                w, h = sizes[c]
                fname = Path(paths[c]).name
                if len(fname) > 28:
                    fname = fname[:13] + "..." + fname[-12:]
                title_line = f"{cls_name} | cluster {gid} | {w}×{h}"
                ax.set_title(title_line, fontsize=7.5, fontweight="bold" if c == 0 else "normal")
                ax.text(0.5, -0.07, fname, transform=ax.transAxes, ha="center", va="top", fontsize=6.2, color="#444444")
    fig.suptitle("Sample near-duplicate clusters kept intact within folds (0 cross-class conflicts)", fontsize=10, fontweight="bold")
    fig.savefig(OUT_FIG / "fig_duplicate_montage.png", dpi=240, bbox_inches="tight")
    plt.close(fig)
    return chosen


def plot_curated_dataset_examples():
    """2 visually diverse exemplars per class, grouped by the 4 supergroups."""
    rows_layout = [
        ("animal", ["butterfly", "cow", "elephant", "fish", "peacock"]),
        ("floral", ["creeper", "flower"]),
        ("geometric", ["geometric", "kambi", "loops"]),
        ("symbol", ["footprint", "om"]),
    ]
    # Pick 2 diverse images per class (1 from early sorted list, 1 from later, preferring square-ish readable images)
    def pick_two(cls_name: str):
        cdir = DATA_ROOT / cls_name
        files = sorted(f for f in cdir.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if len(files) <= 2:
            return files
        # Sample spread indices and maximize color saturation difference (line drawing vs colorful)
        n = len(files)
        idxs = np.linspace(0, n - 1, min(16, n), dtype=int)
        stats = []
        for idx in idxs:
            p = files[idx]
            try:
                with Image.open(p) as im:
                    rgb = im.convert("RGB").resize((64, 64))
                    arr = np.asarray(rgb, dtype=np.float32) / 255.0
                    sat = (arr.max(axis=2) - arr.min(axis=2)).mean()
                    stats.append((sat, p))
            except Exception:
                continue
        if len(stats) < 2:
            return [files[0], files[n // 2]]
        stats.sort(key=lambda t: t[0])
        # Pick one lower-saturation (often line drawing / monochrome) and one higher-saturation (coloured)
        return [stats[min(1, len(stats) - 1)][1], stats[-2 if len(stats) > 2 else -1][1]]

    # 3 rows x 8 cols (12 classes x 2 images = 24 panels) grouped cleanly with supergroup headers in titles
    ordered_classes = [c for g, cs in rows_layout for c in cs]
    n_cls = len(ordered_classes)
    n_rows = 3
    n_cols = 8  # 4 classes per row, 2 images each
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(11.2, 4.7), constrained_layout=True)

    counts = {c: len([f for f in (DATA_ROOT / c).iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]) for c in CLASSES}

    for k, cls_name in enumerate(ordered_classes):
        r = k // 4
        c_pair = (k % 4) * 2
        g = CLASS_TO_GROUP[cls_name]
        imgs = pick_two(cls_name)
        for j, p in enumerate(imgs):
            ax = axes[r, c_pair + j]
            ax.axis("off")
            img = Image.open(p).convert("RGB")
            ax.imshow(img)
            if j == 0:
                ax.set_title(f"{cls_name} (n={counts[cls_name]})", fontsize=7.8, fontweight="bold", loc="left")
            else:
                ax.set_title(f"[{g}]", fontsize=6.8, color="#555555", loc="right")

    fig.savefig(OUT_FIG / "fig_dataset_examples_curated.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    print("Scanning dataset...")
    classes, targets, rel_paths = scan_dataset(DATA_ROOT)
    assert classes == CLASSES, f"Class mismatch: {classes}"
    with open(GROUPS_JSON, "r", encoding="utf-8") as fh:
        group_map = json.load(fh)

    print("Loading 8 focus models...")
    models = {m: load_model(m) for m in FOCUS8}
    y_ref = models["convnext_tiny"][0]
    y_groups = np.array([CLASS_TO_GROUP[CLASSES[y]] for y in y_ref])

    print("1) Computing & plotting supergroup-conditional triage...")
    df_triage = compute_supergroup_triage(models, y_groups)
    plot_supergroup_triage(df_triage)
    print(df_triage[df_triage["model"].isin(["sym_convnext", "msstat_convnext"])].to_string(index=False))

    print("\n2) Computing & plotting 4x4 supergroup confusion heatmap...")
    mats = compute_supergroup_confusion(models)
    plot_supergroup_confusion_4x4(mats)

    print("\n3) Computing cluster-weighted acc, oracle headroom, confidence gap, and MDD...")
    df_sum, df_oracle, df_mdd = compute_summary_upgrades(models, rel_paths, group_map)
    print("\nUpgrade summary (8 focus models):")
    print(df_sum[["model", "img_acc_pct", "cluster_weighted_acc_pct", "conf_gap_correct_minus_error", "ece", "mce", "aurc", "cov_at_95_pct"]].to_string(index=False))
    print("\nOracle headroom:")
    print(df_oracle.to_string(index=False))
    print("\nMDD (80% power, alpha=0.05):")
    print(df_mdd.to_string(index=False))

    print("\n4) Auditing duplicates & generating montage...")
    chosen = audit_and_plot_duplicates(group_map)
    for c in chosen:
        print(f"  cluster {c[3]} ({c[2]}): {c[4]} sizes={c[5]}")

    print("\n5) Generating curated 2-per-class dataset overview...")
    plot_curated_dataset_examples()

    print("\nDone! All tables saved to paper/tables/ and figures to paper/figures/.")


if __name__ == "__main__":
    main()
