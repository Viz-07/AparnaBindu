"""Aggregate benchmark summaries across independent seeds.

The k-fold harness writes ``benchmark_summary.json`` per output directory and refuses to mix
different seeds in one directory (the run manifest is part of the protocol), so multi-seed
experiments live in sibling directories, e.g.:

    python -m kolam_pipeline.benchmark.seed_summary \
        --dirs kolam_results_final kolam_results_seed7 kolam_results_seed21

Every model found in at least two directories is reported as mean +/- sample sd across seeds;
models found once are reported as a single run.  Writes ``seed_summary.md`` and
``seed_summary.csv`` next to the first directory (override with --out).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

METRICS = ("accuracy_mean", "macro_f1_mean")


def load_summary(directory: Path) -> dict:
    path = directory / "benchmark_summary.json"
    if not path.exists():
        raise SystemExit(f"[x] {path} not found; pass a finished benchmark directory")
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)  # sample sd, matches the harness
    return mean, var ** 0.5


def main() -> None:
    ap = argparse.ArgumentParser(description="Mean +/- sd of benchmark metrics across seeds")
    ap.add_argument("--dirs", nargs="+", required=True, help="Finished benchmark output directories")
    ap.add_argument("--out", default=None, help="Directory for seed_summary.* (default: first --dirs)")
    args = ap.parse_args()

    dirs = [Path(d) for d in args.dirs]
    summaries = {d.name: load_summary(d) for d in dirs}
    out = Path(args.out) if args.out else dirs[0]
    out.mkdir(parents=True, exist_ok=True)

    models: dict[str, dict[str, dict]] = {}
    for seed_name, summary in summaries.items():
        for model, row in summary.items():
            models.setdefault(model, {})[seed_name] = row

    lines = ["# Multi-seed summary", "",
             f"Seeds / runs: {', '.join(summaries)}", "",
             "| Model | Runs | Accuracy (mean ± sd) | Macro-F1 (mean ± sd) | Params (M) |",
             "|---|---|---|---|---|"]
    rows = []
    for model in sorted(models):
        runs = models[model]
        accs = [r["accuracy_mean"] for r in runs.values()]
        f1s = [r["macro_f1_mean"] for r in runs.values()]
        acc_m, acc_s = mean_sd(accs)
        f1_m, f1_s = mean_sd(f1s)
        params = next(iter(runs.values())).get("params_m", float("nan"))
        lines.append(f"| {model} | {len(runs)} | {acc_m:.2f} ± {acc_s:.2f} "
                     f"| {f1_m:.2f} ± {f1_s:.2f} | {params} |")
        rows.append([model, len(runs), f"{acc_m:.2f}", f"{acc_s:.2f}",
                     f"{f1_m:.2f}", f"{f1_s:.2f}", params])

    # Per-seed detail so a surprising sd can be traced back to one run.
    lines += ["", "## Per-seed detail", "",
              "| Model | Run | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    for model in sorted(models):
        for seed_name, row in models[model].items():
            lines.append(f"| {model} | {seed_name} | {row['accuracy_mean']:.2f} "
                         f"| {row['macro_f1_mean']:.2f} |")

    (out / "seed_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with open(out / "seed_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "runs", "accuracy_mean", "accuracy_sd", "macro_f1_mean", "macro_f1_sd", "params_m"])
        w.writerows(rows)

    print(f"[+] Wrote {out / 'seed_summary.md'} and {out / 'seed_summary.csv'}")


if __name__ == "__main__":
    main()
