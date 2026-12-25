"""Mine the completed Kolam benchmark into paper-ready figures and tables.

Inputs : the curated analysis bundle extracted to _results_local/kolam_analysis
         (models/*/fold_*_data.npz with labels/preds/probs/feats/test_idx),
         the raw dataset (kolam_folders) and duplicate_groups.json.
Outputs: _results_local/paper_figs/*.png + *.csv + mining_summary.md

Run:  python analysis/paper_mining.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.manifold import TSNE

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

REPO = Path(__file__).resolve().parents[1]
ANALYSIS = REPO / "_results_local" / "kolam_analysis"
MODELS_DIR = ANALYSIS / "models"
DATA_DIR = REPO / "kolam_folders"
GROUPS_JSON = ANALYSIS / "duplicate_groups.json"
OUT = REPO / "_results_local" / "paper_outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for _d in (OUT, FIG, TAB):
    _d.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

FOCUS = ["msstat_convnext", "dca_convnext", "gabor_convnext", "convnext_nano",
         "sym_convnext", "convnext_tiny", "kolam_hybrid"]
CLASSES = ["butterfly", "cow", "creeper", "elephant", "fish", "flower",
           "footprint", "geometric", "kambi", "loops", "om", "peacock"]
SUPERGROUPS = {
    "animal": {"butterfly", "cow", "elephant", "fish", "peacock"},
    "symbol": {"footprint", "om"},
    "geometric": {"geometric", "kambi", "loops"},
    "floral": {"creeper", "flower"},
}
CLASS_TO_GROUP = {c: g for g, cs in SUPERGROUPS.items() for c in cs}
PALETTE = plt.cm.tab20(np.linspace(0, 1, len(CLASSES)))
COLOR = {c: PALETTE[i] for i, c in enumerate(CLASSES)}


# ---------------------------------------------------------------- dataset order
def scan_dataset(data_root: Path):
    """Reproduce KolamFullDataset._scan_images ordering (class dirs sorted, files sorted)."""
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


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def macro_f1(y, p, k):
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    denom = np.bincount(p, minlength=k) + np.bincount(y, minlength=k)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0).mean() * 100)


# ---------------------------------------------------------------- load results
def load_all():
    models = {}
    ref_idx = None
    for mdir in sorted(MODELS_DIR.iterdir()):
        files = sorted(mdir.glob("fold_*_data.npz"), key=lambda p: int(p.stem.split("_")[1]))
        if len(files) != 5:
            print(f"[!] skipping {mdir.name}: {len(files)} folds")
            continue
        ys, ps, probs, idx, feats = [], [], [], [], []
        for f in files:
            d = np.load(f)
            ys.append(d["labels"]); ps.append(d["preds"])
            probs.append(d["probs"]); idx.append(d["test_idx"])
            feats.append(d["feats"])
        y = np.concatenate(ys); p = np.concatenate(ps)
        pr = np.concatenate(probs); ix = np.concatenate(idx)
        ft = np.concatenate(feats)
        if ref_idx is None:
            ref_idx = ix
        assert np.array_equal(ix, ref_idx), f"{mdir.name}: held-out order differs"
        models[mdir.name] = {"y": y, "p": p, "probs": pr, "idx": ix, "feats": ft}
    return models


# ---------------------------------------------------------------- 1. sanity + mining tables
def pooled_tables(models, targets, rel_paths, cluster_of):
    rows = []
    for name, m in models.items():
        y, p = m["y"], m["p"]
        correct = p == y
        # cross-supergroup error rate
        err = ~correct
        tg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in y])
        pg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in p])
        cross = float((tg[err] != pg[err]).mean() * 100) if err.any() else float("nan")
        rows.append({
            "model": name,
            "n": len(y),
            "accuracy": 100 * correct.mean(),
            "macro_f1": macro_f1(y, p, len(CLASSES)),
            "mean_conf": float(m["probs"].max(1).mean()),
            "cross_group_err_pct": cross,
            "errors": int(err.sum()),
        })
    df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    df.to_csv(TAB / "pooled_summary.csv", index=False)

    # duplicate-cluster sanity inside pooled test sets
    sizes = np.bincount(cluster_of)
    n_multi = int((sizes > 1).sum())
    n_multi_imgs = int(sizes[sizes > 1].sum())
    return df, n_multi, n_multi_imgs


def confusion_pairs(models, top=12):
    lines = ["# Top confusion pairs (pooled held-out, all 5 folds)", ""]
    for name in FOCUS:
        m = models[name]
        y, p = m["y"], m["p"]
        pairs = Counter(zip(y[p != y].tolist(), p[p != y].tolist()))
        lines.append(f"## {name}")
        lines.append("| true | pred | count | % of model errors |")
        lines.append("| :--- | :--- | ---: | ---: |")
        n_err = int((p != y).sum())
        for (t, pr), c in pairs.most_common(top):
            lines.append(f"| {CLASSES[t]} | {CLASSES[pr]} | {c} | {100 * c / n_err:.1f}% |")
        lines.append("")
    (TAB / "confusion_pairs.md").write_text("\n".join(lines), encoding="utf-8")


def per_class_recall(models):
    rows = []
    for name, m in models.items():
        y, p = m["y"], m["p"]
        for ci, c in enumerate(CLASSES):
            k = int((y == ci).sum())
            hit = int(((y == ci) & (p == ci)).sum())
            r, lo, hi = wilson_ci(hit, k)
            rows.append({"model": name, "class": c, "support": k,
                         "recall": 100 * r, "lo": 100 * lo, "hi": 100 * hi})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "per_class_recall_ci.csv", index=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    order = df.groupby("class")["recall"].mean().sort_values(ascending=True).index.tolist()
    width = 0.8 / len(FOCUS)
    for j, name in enumerate(FOCUS):
        sub = df[df.model == name].set_index("class").loc[order]
        ax.errorbar(np.arange(len(order)) + (j - len(FOCUS) / 2) * width,
                    sub["recall"], yerr=[sub["recall"] - sub["lo"], sub["hi"] - sub["recall"]],
                    fmt="o", ms=4, lw=1.4, capsize=2, label=name, color=PALETTE[j])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, rotation=35, ha="right")
    ax.set_xlabel("class (ordered by mean recall across the seven models)")
    ax.set_ylabel("per-class recall (%) with 95% Wilson CI")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_per_class_recall.png", dpi=200)
    plt.close(fig)
    return df


# ---------------------------------------------------------------- 2. selective prediction
def selective_prediction(models):
    rows, curves = [], {}
    for name, m in models.items():
        conf = m["probs"].max(1)
        correct = (m["p"] == m["y"]).astype(float)
        order = np.argsort(-conf)
        c_sorted, corr_sorted = conf[order], correct[order]
        n = len(c_sorted)
        cum_acc = np.cumsum(corr_sorted) / np.arange(1, n + 1)
        risk = 1 - cum_acc
        coverage = np.arange(1, n + 1) / n
        aurc = float(risk.mean())
        e_aurc = float((risk - (1 - np.sort(corr_sorted)[::-1].cumsum() / np.arange(1, n + 1))).mean())
        # review budget: the largest prefix of most-confident images whose
        # cumulative accuracy still meets the target (cum_acc is non-monotonic)
        def review_budget(target):
            hits = np.flatnonzero(cum_acc >= target)
            return float(coverage[hits[-1]]) if len(hits) else 0.0
        cov95 = review_budget(0.95)
        cov90 = review_budget(0.90)
        rows.append({"model": name, "accuracy": 100 * correct.mean(), "aurc": aurc,
                     "e_aurc": e_aurc, "coverage@acc95": 100 * cov95,
                     "coverage@acc90": 100 * cov90,
                     "risk@cov80": float(risk[int(0.8 * n) - 1]),
                     "n_auto@acc95": int(cov95 * n)})
        curves[name] = (coverage, risk)
    df = pd.DataFrame(rows).sort_values("aurc")
    df.to_csv(TAB / "selective_prediction.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for j, name in enumerate(FOCUS):
        cov, risk = curves[name]
        ax.plot(cov, risk, lw=1.8, label=name, color=PALETTE[j])
    ax.axhline(0.05, color="grey", ls=":", lw=1)
    ax.text(0.99, 0.052, "95% accuracy (5% error)", fontsize=8, color="0.35",
            ha="right", va="bottom")
    ax.set_xlabel("coverage (fraction of images auto-accepted)")
    ax.set_ylabel("error rate on accepted images")
    ax.set_xlim(0, 1); ax.set_ylim(0, 0.22)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_risk_coverage.png", dpi=220)
    plt.close(fig)
    return df


# ---------------------------------------------------------------- 3. misclassification gallery
def misclass_gallery(models, targets, rel_paths, cluster_of, per_model=8):
    """One diverse, deduplicated gallery of confident errors for the focus model."""
    name = "msstat_convnext"
    m = models[name]
    conf = m["probs"].max(1)
    wrong = np.where(m["p"] != m["y"])[0]
    order = wrong[np.argsort(-conf[wrong])]
    seen_clusters, picked = set(), []
    for i in order:
        cl = cluster_of[m["idx"][i]]
        if cl in seen_clusters:
            continue
        seen_clusters.add(cl)
        picked.append(i)
        if len(picked) >= per_model:
            break
    rows = []
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for ax, i in zip(axes.ravel(), picked):
        cl_i = int(cluster_of[m["idx"][i]])
        img_path = DATA_DIR / rel_paths[int(m["idx"][i])]
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"{CLASSES[m['y'][i]]} → {CLASSES[m['p'][i]]}  ({conf[i]:.2f})",
                     fontsize=9, color="firebrick")
        ax.axis("off")
        rows.append({"model": name, "image": rel_paths[int(m["idx"][i])],
                     "true": CLASSES[m["y"][i]], "pred": CLASSES[m["p"][i]],
                     "confidence": float(conf[i]), "cluster": cl_i})
    for ax in axes.ravel()[len(picked):]:
        ax.axis("off")
    fig.suptitle(f"{name}: confident held-out misclassifications (one per duplicate cluster)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig_misclass_gallery.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TAB / "misclass_gallery_msstat.csv", index=False)


# ---------------------------------------------------------------- 4. cost / accuracy Pareto
def parse_benchmark_table():
    text = (ANALYSIS / "reports" / "benchmark_table.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        mm = re.match(r"\|\s*\*{0,2}([\w\d_]+)\*{0,2}\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|"
                      r"\s*([\d.]+)\s*±\s*([\d.]+)\s*\|\s*([\d.]+)\s*±\s*([\d.]+)\s*\|", line)
        if mm:
            rows.append({"model": mm.group(1), "res": int(mm.group(2)),
                         "params_m": float(mm.group(3)), "latency_ms": float(mm.group(4)),
                         "acc": float(mm.group(5)), "acc_sd": float(mm.group(6)),
                         "f1": float(mm.group(7)), "f1_sd": float(mm.group(8))})
    return pd.DataFrame(rows)


def pareto_plot(df):
    """Two-panel accuracy-versus-parameters plot.

    Panel A shows all evaluated models (including low-accuracy baselines);
    Panel B zooms the 14-30 M, 75-87% region and labels every model there.
    """
    df = df.copy()
    df2 = df.sort_values("params_m")
    front = [df2.iloc[0]]
    for _, r in df2.iloc[1:].iterrows():
        if r["acc"] > front[-1]["acc"]:
            front.append(r)
    fx = [r["params_m"] for r in front]
    fy = [r["acc"] for r in front]
    upper7 = {
        "convnext_nano", "msstat_convnext", "dca_convnext", "gabor_convnext",
        "sym_convnext", "taxo_convnext", "convnext_tiny",
    }

    def style(model, panel="A"):
        scale = 1.0 if panel == "A" else 0.82
        if model in upper7:
            return "#2b6cb0", 46 * scale, "#102a43", 0.65
        return "#9ecae1", 32 * scale, "#5b7fa0", 0.55

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.65,
    })
    fig = plt.figure(figsize=(7.0, 3.5), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.08, 1.0], wspace=0.31,
        left=0.079, right=0.800, bottom=0.225, top=0.915,
    )
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])

    for ax in (axA, axB):
        ax.grid(True, color="#b9c2cc", alpha=0.35, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.step(fx, fy, where="post", color="#555555", lw=1.0,
                ls=(0, (4, 3)), alpha=0.85, zorder=1)
        ax.set_xlabel("Parameters (M)", fontsize=7.4, labelpad=2.5)

    axA.set_ylabel("Held-out accuracy (%)", fontsize=7.4, labelpad=3)
    axA.set_title("A  Overall comparison", loc="left", fontsize=8.6,
                  fontweight="bold", pad=5)
    axB.set_title("B  High-performance region", loc="left", fontsize=8.6,
                  fontweight="bold", pad=5)

    # ---------------- Panel A: all 14 evaluated models
    axA.set_xlim(1.0, 44.0)
    axA.set_ylim(20.0, 89.0)
    axA.set_xticks([5, 10, 15, 20, 25, 30, 35, 40])
    axA.set_yticks([20, 30, 40, 50, 60, 70, 80])
    axA.tick_params(labelsize=6.7, length=2.3, width=0.55, pad=2.5)

    # Shade the region shown in Panel B.
    axA.add_patch(Rectangle(
        (14.0, 75.0), 16.0, 12.0, facecolor="#4a78a8", alpha=0.055,
        edgecolor="#6b8fb5", linewidth=0.7, linestyle=(0, (3, 2)),
        zorder=1.2,
    ))
    axA.text(29.80, 87.35, "Panel B", fontsize=6.0, color="#41658a",
             ha="right", va="bottom", zorder=2)

    for _, r in df.iterrows():
        c, s, e, lw = style(r["model"], "A")
        axA.scatter(r["params_m"], r["acc"], s=s, color=c,
                    edgecolor=e, linewidths=lw, zorder=3)

    # Labels for models outside the crowded high-performance cluster.
    labels_a = {
        "efficientnet_b0": (4.35, 68.0, "left", "center"),
        "multiscale_dcca": (9.95, 24.4, "left", "center"),
        "convnext_nano": (14.60, 87.65, "right", "center"),
        "efficientnet_b4": (14.45, 72.8, "right", "center"),
        "dcam_net": (20.95, 73.9, "left", "center"),
        "vit_small": (23.15, 81.25, "left", "center"),
        "kolam_hybrid": (32.70, 82.0, "left", "center"),
    }
    for m, (xt, yt, ha, va) in labels_a.items():
        r = df[df["model"] == m].iloc[0]
        axA.annotate(
            m, xy=(r["params_m"], r["acc"]), xytext=(xt, yt),
            textcoords="data", fontsize=6.3, ha=ha, va=va,
            color="#1f2933", zorder=4,
            arrowprops=dict(arrowstyle="-", color="#7a7a7a", lw=0.45,
                            shrinkA=1.2, shrinkB=2.2),
        )

    # ---------------- Panel B: high-performance region (14-30 M, 75-87%)
    axB.set_xlim(14.0, 30.0)
    axB.set_ylim(75.0, 87.0)
    axB.set_xticks([14, 16, 18, 20, 22, 24, 26, 28, 30])
    axB.set_yticks([75, 78, 81, 84, 87])
    axB.tick_params(labelsize=6.7, length=2.3, width=0.55, pad=2.5)

    for _, r in df.iterrows():
        if 14.0 <= r["params_m"] <= 30.0 and 75.0 <= r["acc"] <= 87.0:
            c, s, e, lw = style(r["model"], "B")
            axB.scatter(r["params_m"], r["acc"], s=s, color=c,
                        edgecolor=e, linewidths=lw, zorder=3)

    labels_b = {
        "convnext_nano": (15.45, 86.05, "left", "#172533", 6.3),
        "efficientnet_b4": (16.35, 79.35, "left", "#4a5a68", 6.0),
        "dcam_net": (20.70, 75.55, "left", "#4a5a68", 6.0),
        "vit_small": (22.45, 81.15, "left", "#4a5a68", 6.0),
        "convnext_tiny_224": (26.85, 81.75, "right", "#4a5a68", 6.0),
    }
    for m, (xt, yt, ha, col, fs) in labels_b.items():
        r = df[df["model"] == m].iloc[0]
        axB.annotate(
            m, xy=(r["params_m"], r["acc"]), xytext=(xt, yt),
            textcoords="data", fontsize=fs, ha=ha, va="center",
            color=col, zorder=4,
            arrowprops=dict(arrowstyle="-", color="#7a7a7a", lw=0.45,
                            shrinkA=1.0, shrinkB=2.0),
        )

    # Six tightly packed upper models: right-margin labels with leader lines.
    right_labels = [
        ("msstat_convnext", 86.60),
        ("dca_convnext", 85.95),
        ("gabor_convnext", 85.30),
        ("sym_convnext", 84.65),
        ("taxo_convnext", 84.00),
        ("convnext_tiny", 83.30),
    ]
    for m, yt in right_labels:
        r = df[df["model"] == m].iloc[0]
        axB.annotate(
            m, xy=(r["params_m"], r["acc"]), xytext=(30.18, yt),
            textcoords="data", fontsize=6.3, ha="left", va="center",
            color="#172533", annotation_clip=False, zorder=5,
            arrowprops=dict(arrowstyle="-", color="#5b6b7a", lw=0.5,
                            shrinkA=1.0, shrinkB=2.0),
        )

    # Shared legend below the panels.
    handles = [
        Line2D([0], [0], color="#2b6cb0", marker="o", markersize=4.1,
               markeredgecolor="#102a43", markeredgewidth=0.65, lw=0,
               label="Upper-cluster models (Panel B)"),
        Line2D([0], [0], color="#9ecae1", marker="o", markersize=3.5,
               markeredgecolor="#5b7fa0", markeredgewidth=0.55, lw=0,
               label="Other baselines"),
        Line2D([0], [0], color="#555555", lw=1.0, ls=(0, (4, 3)),
               label="Pareto frontier"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.43, 0.012),
               ncol=3, fontsize=6.35, frameon=False, handlelength=1.8,
               handletextpad=0.5, columnspacing=1.8, borderaxespad=0.0)

    fig.savefig(FIG / "fig_pareto_cost_accuracy.png", dpi=300,
                facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 5. seed stability
def seed_stability():
    text = (ANALYSIS / "reports" / "seed_summary.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        mm = re.match(r"\|\s*(\w+)\s*\|\s*(\S+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if mm and mm.group(2) in ("kolam_results_final", "kolam_results_final_seed7",
                                  "kolam_results_final_seed21"):
            seed = {"kolam_results_final": 42, "kolam_results_final_seed7": 7,
                    "kolam_results_final_seed21": 21}[mm.group(2)]
            rows.append({"model": mm.group(1), "seed": seed,
                         "acc": float(mm.group(3)), "f1": float(mm.group(4))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "seed_stability_points.csv", index=False)
    three = [m for m in ("convnext_tiny", "dca_convnext", "msstat_convnext")
             if m in set(df.model)]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    seed_order = [42, 7, 21]
    style = {
        "convnext_tiny": ("#2b6cb0", "o"),
        "dca_convnext": ("#2f9e44", "s"),
        "msstat_convnext": ("#e8590c", "^"),
    }
    for ax, metric in zip(axes, ["acc", "f1"]):
        x = np.arange(len(seed_order))
        for model in three:
            sub = df[df.model == model].set_index("seed").loc[seed_order]
            color, marker = style[model]
            ax.plot(x, sub[metric].values, "-", color=color, lw=2.0, zorder=2)
            ax.plot(x, sub[metric].values, marker, color=color, ms=8,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3,
                    label=model)
            ax.axhline(sub[metric].mean(), color=color, ls=":", lw=1.1, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"seed {s}" for s in seed_order])
        ax.set_ylabel("accuracy (%)" if metric == "acc" else "macro-F1 (%)")
        vals = df[df.model.isin(three)][metric].values
        span = float(vals.max() - vals.min())
        ax.set_ylim(vals.min() - 0.3 * span, vals.max() + 0.3 * span)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_title("Accuracy"); axes[1].set_title("Macro-F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Seed sensitivity (dotted = three-seed mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig_seed_stability.png", dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------- 6. calibration
def calibration(models):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rows = []
    for j, name in enumerate(FOCUS):
        m = models[name]
        conf = m["probs"].max(1)
        correct = (m["p"] == m["y"]).astype(float)
        # match diagnostics.py: 15 equal-width bins on top-1 confidence
        edges = np.linspace(0.0, 1.0, 16)
        bins = np.clip(np.digitize(conf, edges[1:-1], right=False), 0, 14)
        accs, confs = [], []
        ece = 0.0
        for b in range(15):
            sel = bins == b
            if sel.sum() == 0:
                continue
            accs.append(correct[sel].mean()); confs.append(conf[sel].mean())
            ece += sel.sum() / len(conf) * abs(correct[sel].mean() - conf[sel].mean())
        rows.append({"model": name, "ece_10bin": ece})
        axes[0].plot(confs, accs, "o-", lw=1.5, ms=4, label=name, color=PALETTE[j])
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    axes[0].set_xlabel("predicted confidence"); axes[0].set_ylabel("observed accuracy")
    axes[0].set_title("reliability (top-1 confidence)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=7)

    df = pd.read_csv(ANALYSIS / "reports" / "diagnostics_metrics.csv")
    sub = df[df.model.isin(FOCUS)].set_index("model").loc[FOCUS]
    x = np.arange(len(FOCUS))
    axes[1].bar(x - 0.2, sub["ece"], 0.4, label="ECE", color=PALETTE[0])
    axes[1].bar(x + 0.2, sub["brier"], 0.4, label="Brier", color=PALETTE[1])
    axes[1].set_xticks(x); axes[1].set_xticklabels(FOCUS, rotation=30, ha="right", fontsize=8)
    axes[1].set_title("calibration metrics"); axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(TAB / "calibration_recomputed.csv", index=False)


# ---------------------------------------------------------------- 7. t-SNE
def tsne_panels(models, targets):
    for name in ["convnext_tiny", "msstat_convnext"]:
        feats = models[name]["feats"]
        if feats.shape[0] != len(targets):
            print(f"[!] tsne skipped for {name}: feats {feats.shape}")
            continue
        emb = TSNE(n_components=2, perplexity=30, init="pca",
                   random_state=0).fit_transform(feats)
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        for ci, c in enumerate(CLASSES):
            sel = models[name]["y"] == ci
            ax.scatter(emb[sel, 0], emb[sel, 1], s=6, color=COLOR[c], label=c, alpha=0.75, lw=0)
        ax.set_title(f"t-SNE of penultimate features — {name}")
        ax.legend(fontsize=7, markerscale=1.6, ncol=2, loc="best", framealpha=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(FIG / f"fig_tsne_{name}.png", dpi=200)
        plt.close(fig)


# ---------------------------------------------------------------- 8. cross-group error bar
def supergroup_errors(models):
    names = sorted(models)
    vals = []
    for name in names:
        m = models[name]
        err = m["p"] != m["y"]
        tg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in m["y"]])
        pg = np.array([CLASS_TO_GROUP[CLASSES[c]] for c in m["p"]])
        vals.append(100 * (tg[err] != pg[err]).mean())
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(names, vals, color="steelblue", edgecolor="k", linewidth=0.4)
    ax.axhline(75, color="grey", ls=":", lw=1)
    ax.set_ylabel("errors that cross a supergroup (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_cross_supergroup_errors.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- 9. pooled confusion + delta recall
def confusion_fig(models):
    import seaborn as sns
    names = ["convnext_tiny", "msstat_convnext"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4))
    for ax, name in zip(axes, names):
        m = models[name]
        cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=float)
        np.add.at(cm, (m["y"], m["p"]), 1)
        cm_norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        sns.heatmap(cm_norm, ax=ax, cmap="Blues", vmin=0, vmax=1,
                    xticklabels=CLASSES, yticklabels=CLASSES,
                    cbar_kws={"shrink": 0.8}, square=True,
                    annot=True, fmt=".2f", annot_kws={"size": 6})
        ax.set_title(f"{name} (row-normalised, pooled held-out)")
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.tick_params(axis="x", rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_confusion_pooled.png", dpi=200)
    plt.close(fig)


def delta_recall_fig(models):
    a = models["msstat_convnext"]; b = models["convnext_tiny"]
    rows = []
    for ci, c in enumerate(CLASSES):
        for tag, m in (("msstat", a), ("tiny", b)):
            k = int((m["y"] == ci).sum())
            hit = int(((m["y"] == ci) & (m["p"] == ci)).sum())
            rows.append({"class": c, "model": tag, "recall": 100 * hit / max(k, 1), "support": k})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="class", columns="model", values="recall").loc[CLASSES]
    piv["delta"] = piv["msstat"] - piv["tiny"]
    piv.to_csv(TAB / "delta_recall_msstat_vs_tiny.csv")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = [COLOR[c] for c in CLASSES]
    ax.bar(CLASSES, piv["delta"], color=colors, edgecolor="k", linewidth=0.4)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Δ recall: msstat − convnext_tiny (pp)")
    ax.tick_params(axis="x", rotation=35)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG / "fig_delta_recall_msstat_vs_tiny.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    classes, targets, rel_paths = scan_dataset(DATA_DIR)
    assert classes == CLASSES, classes
    mapping = json.loads(GROUPS_JSON.read_text(encoding="utf-8"))
    next_id = 10_000_000
    cluster_of = np.empty(len(rel_paths), dtype=np.int64)
    for i, pth in enumerate(rel_paths):
        if pth in mapping:
            cluster_of[i] = int(mapping[pth])
        else:
            next_id += 1
            cluster_of[i] = next_id

    print("[*] loading 14 models x 5 folds ...")
    models = load_all()
    print(f"[+] loaded {len(models)} models, N={len(next(iter(models.values()))['y'])} pooled images")

    df, n_multi, n_multi_imgs = pooled_tables(models, targets, rel_paths, cluster_of)
    print(df.to_string(index=False))
    print(f"[i] {n_multi} duplicate clusters ({n_multi_imgs} images) in the pooled test set")

    confusion_pairs(models)
    per_class_recall(models)
    sel = selective_prediction(models)
    print("\nselective prediction:")
    print(sel.to_string(index=False))
    misclass_gallery(models, targets, rel_paths, cluster_of)
    pareto_plot(parse_benchmark_table())
    seed_stability()
    calibration(models)
    supergroup_errors(models)
    print("[*] t-SNE (2 models, ~2-4 min) ...")
    tsne_panels(models, targets)
    confusion_fig(models)
    delta_recall_fig(models)

    print(f"\n[+] all outputs written to {OUT}")


if __name__ == "__main__":
    main()
