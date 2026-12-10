"""
Post-hoc diagnostics for the Kolam benchmark (numpy / scipy / scikit-learn; no GPU).

Consumes the per-fold prediction dumps written by the benchmark (kfold_benchmark)
(<results_dir>/<model>/fold_*_data.npz -> labels, preds, probs, test_idx) and reports, for every
model, the metrics that matter once macro-AUC is saturated:

  Task 2 - taxonomy / supergroup analysis
    * top-2 accuracy (overall and per class),
    * a supergroup confusion table and the within- vs cross-supergroup error split
      ("why do models fail?" - most errors are expected to stay inside a supergroup).

  Task 3 - calibration and per-class uncertainty
    * expected calibration error (ECE) and multiclass Brier score,
    * top-2 accuracy,
    * per-class recall with a 95% bootstrap confidence interval,
    * a reliability diagram (diagnostics_reliability.png).

Run:  python -m kolam_pipeline.benchmark.diagnostics --results_dir kolam_results_final --data_dir kolam_folders
"""
import argparse
import json
from pathlib import Path

import numpy as np


# 12 fine classes -> 4 semantic supergroups (used for the taxonomy analysis).
SUPERGROUPS = {
    "animal": {"butterfly", "cow", "elephant", "fish", "peacock"},
    "symbol": {"footprint", "om"},
    "geometric": {"geometric", "kambi", "loops"},
    "floral": {"creeper", "flower"},
}


def class_names(data_dir: Path):
    return sorted(d.name for d in data_dir.iterdir() if d.is_dir())


def load_model(model_dir: Path):
    files = sorted(model_dir.glob("fold_*_data.npz"), key=lambda p: int(p.stem.split("_")[1]))
    files = [f for f in files if "preds" in np.load(f).files]
    if not files:
        return None
    ys, ps, pr, idx, folds = [], [], [], [], []
    for i, f in enumerate(files, 1):
        d = np.load(f)
        ys.append(d["labels"]); ps.append(d["preds"]); pr.append(d["probs"]); idx.append(d["test_idx"])
        folds.append(i)
    return {"y": np.concatenate(ys), "preds": np.concatenate(ps), "probs": np.concatenate(pr),
            "idx": np.concatenate(idx), "n_folds": len(files), "folds": folds}


def top2_accuracy(probs, y):
    top2 = np.argsort(probs, axis=1)[:, -2:]
    return float(np.any(top2 == y[:, None], axis=1).mean())


def expected_calibration_error(probs, y, n_bins=15):
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, mce = 0.0, 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        gap = abs(correct[m].mean() - conf[m].mean())
        ece += (m.sum() / n) * gap
        mce = max(mce, gap)
    return float(ece), float(mce)


def brier_multiclass(probs, y, k):
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y)), y] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def bootstrap_recall_ci(preds_c, y_c, n_boot=2000, seed=0):
    if len(y_c) == 0:
        return float("nan"), float("nan"), float("nan")
    correct = (preds_c == y_c).astype(float)
    acc = correct.mean()
    rng = np.random.default_rng(seed)
    boots = correct[rng.integers(0, len(correct), size=(n_boot, len(correct)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(acc), float(lo), float(hi)


def macro_f1(y, p, k):
    tp = np.bincount(y[y == p], minlength=k).astype(float)
    denom = np.bincount(p, minlength=k) + np.bincount(y, minlength=k)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def supergroup_of(idx, group_by_index):
    """Map an array of class indices to their supergroup names."""
    return group_by_index[np.asarray(idx, dtype=int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="kolam_results_final")
    ap.add_argument("--data_dir", default="kolam_folders")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--min_folds", type=int, default=0, help="Skip models with fewer folds than this")
    args = ap.parse_args()

    root = Path(args.results_dir)
    classes = class_names(Path(args.data_dir))
    k = len(classes)
    group_of_class = {}
    for g, members in SUPERGROUPS.items():
        for c in members:
            group_of_class[c] = g
    assert all(c in group_of_class for c in classes), "some classes are not in SUPERGROUPS"
    group_by_index = np.array([group_of_class[c] for c in classes])  # index -> supergroup name

    models = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        m = load_model(d)
        if m is not None:
            models[d.name] = m
    if not models:
        raise SystemExit("No fold_*_data.npz with predictions found. "
                         "Run kolam_pipeline.benchmark.kfold_benchmark first.")

    max_folds = max(m["n_folds"] for m in models.values())
    complete = [n for n, m in models.items() if m["n_folds"] == max_folds]
    skipped = [n for n in models if n not in complete]
    if skipped:
        print(f"[!] Skipping incomplete models (< {max_folds} folds): {skipped}")

    lines = ["# Benchmark diagnostics (tasks 2 & 3)", "",
             f"Pooled over the held-out folds of each model; complete models: {', '.join(complete)}.", ""]
    metrics_rows = []
    perclass_rows = []
    super_rows = []

    # ---------------- Task 3: calibration / top-2 / Brier ----------------
    lines += ["## Calibration, top-2 and Brier (task 3)", "",
              "| Model | Acc (%) | Top-2 (%) | Macro-F1 (%) | Brier | ECE | MCE |",
              "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for n in complete:
        m = models[n]
        acc = float((m["preds"] == m["y"]).mean() * 100)
        t2 = top2_accuracy(m["probs"], m["y"]) * 100
        f1 = macro_f1(m["y"], m["preds"], k) * 100
        br = brier_multiclass(m["probs"], m["y"], k)
        ece, mce = expected_calibration_error(m["probs"], m["y"])
        lines.append(f"| {n} | {acc:.2f} | {t2:.2f} | {f1:.2f} | {br:.4f} | {ece:.4f} | {mce:.4f} |")
        metrics_rows.append([n, f"{acc:.2f}", f"{t2:.2f}", f"{f1:.2f}", f"{br:.4f}", f"{ece:.4f}", f"{mce:.4f}"])

    # per-class recall CI (pooled over complete models? report per model)
    lines += ["", "### Per-class recall, 95% bootstrap CI (per model)", ""]
    for n in complete:
        m = models[n]
        lines += [f"**{n}**", "", "| Class | Support | Recall | 95% CI |", "| :--- | :---: | :---: | :---: |"]
        for ci, cname in enumerate(classes):
            mask = m["y"] == ci
            acc, lo, hi = bootstrap_recall_ci(m["preds"][mask], m["y"][mask], args.n_boot)
            lines.append(f"| {cname} | {int(mask.sum())} | {acc:.3f} | [{lo:.3f}, {hi:.3f}] |")
            perclass_rows.append([n, cname, int(mask.sum()), f"{acc:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
        lines.append("")

    # ---------------- Task 2: supergroup analysis ----------------
    lines += ["## Supergroup / taxonomy analysis (task 2)", "",
              f"Supergroups: " + "; ".join(f"{g} = {{{', '.join(sorted(v))}}}" for g, v in SUPERGROUPS.items()), "",
              "| Model | Top-2 (%) | Errors | Within-group errors | Cross-group errors | Cross (%) |",
              "| :--- | :---: | :---: | :---: | :---: | :---: |"]
    groups_sorted = sorted(SUPERGROUPS)
    for n in complete:
        m = models[n]
        wrong = m["preds"] != m["y"]
        tg = supergroup_of(m["y"], group_by_index)
        pg = supergroup_of(m["preds"], group_by_index)
        n_err = int(wrong.sum())
        cross = int((wrong & (tg != pg)).sum())
        within = n_err - cross
        t2 = top2_accuracy(m["probs"], m["y"]) * 100
        lines.append(f"| {n} | {t2:.2f} | {n_err} | {within} | {cross} | "
                     f"{100 * cross / max(n_err, 1):.1f}% |")

    # supergroup confusion table for the reference model (convnext_tiny if present)
    ref = "convnext_tiny" if "convnext_tiny" in complete else complete[0]
    m = models[ref]
    tg = supergroup_of(m["y"], group_by_index)
    pg = supergroup_of(m["preds"], group_by_index)
    lines += ["", f"### Supergroup confusion (predicted) - {ref}", "",
              "| True \\ Pred | " + " | ".join(groups_sorted) + " | Total |",
              "| :--- | " + " | ".join(":---:" for _ in groups_sorted) + " | :---: |"]
    for a in groups_sorted:
        row = [f"| **{a}** "]
        tot = 0
        for b in groups_sorted:
            c = int(((tg == a) & (pg == b)).sum())
            tot += c
            row.append(f"| {c} ")
        row.append(f"| {tot} |")
        lines.append("".join(row))
        for b in groups_sorted:
            super_rows.append([ref, a, b, int(((tg == a) & (pg == b)).sum())])

    # ---------------- write files ----------------
    (root / "diagnostics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import csv
    with open(root / "diagnostics_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "accuracy", "top2", "macro_f1", "brier", "ece", "mce"])
        w.writerows(metrics_rows)
    with open(root / "diagnostics_per_class.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "class", "support", "recall", "ci_lo", "ci_hi"])
        w.writerows(perclass_rows)
    with open(root / "diagnostics_supergroup.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "true_group", "pred_group", "count"])
        w.writerows(super_rows)

    # reliability diagram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        for n in complete:
            conf = models[n]["probs"].max(axis=1)
            corr = (models[n]["probs"].argmax(axis=1) == models[n]["y"]).astype(float)
            xs, ys = [], []
            for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
                mask = (conf > lo) & (conf <= hi)
                if mask.sum():
                    xs.append(conf[mask].mean()); ys.append(corr[mask].mean())
            ax.plot(xs, ys, "o-", label=n, lw=1.5, ms=3)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_xlabel("Predicted confidence"); ax.set_ylabel("Empirical accuracy")
        ax.set_title("Reliability diagram (pooled held-out folds)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        fig.tight_layout(); fig.savefig(root / "diagnostics_reliability.png", dpi=200); plt.close(fig)
        print(f"[+] Wrote {root / 'diagnostics_reliability.png'}")
    except Exception as e:
        print(f"[-] reliability diagram skipped: {e}")

    print(f"[+] Wrote {root / 'diagnostics.md'}, diagnostics_metrics.csv, diagnostics_per_class.csv, diagnostics_supergroup.csv")
    print("\n".join(lines[:14]))


if __name__ == "__main__":
    main()
