"""Canonical figures and tables for the final study."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

import numpy as np

from pgm_asc.report.style import INK, pyplot, save_figure
from pgm_asc.utils import read_json
from pgm_asc.v2.cluster_policy import ABLATIONS, FINAL, HISTORY, RIDGE_CONTROL
from pgm_asc.v2.report import BASELINES, DATASET, MODEL, NAMES, figure
from pgm_asc.v2.study import OUTPUT


COMPARISON = (FINAL, "M1", "M2_cluster_gain", "M3_cluster_transition", *BASELINES)
README_COMPARISON = (FINAL, *BASELINES)
ABLATION_LABELS = {
    "no_certainty": "Remove self-certainty", "no_vote_count": "Remove candidate vote count",
    "plurality": "Select by plurality", "no_other_input": "Remove explicit OTHER input",
    "seen_only": "Condition confidence on seen answers", "no_other_state": "Fit selector without OTHER",
    RIDGE_CONTROL: "Regress net gain", "repair_only": "Ignore predicted damage", "one_step": "Use horizon 1 only",
    "per_response": "Normalize by responses", "confidence_only": "Stop by posterior threshold",
    "no_valid_count": "Remove total valid response count",
}


def load_cells(models, datasets, output=OUTPUT):
    paths = [output / "cells" / f"{m}_{d}.json" for m in models for d in datasets]
    missing = [str(p.name) for p in paths if not p.is_file()]
    if missing:
        raise SystemExit("Missing study results for " + ", ".join(missing) + ". Run `pgm study run` first.")
    return [read_json(path) for path in paths]


def plot(results, out, *, frontier=False, methods=COMPARISON):
    title = "Best test accuracy within each token budget" if frontier else "Test accuracy across stopping thresholds"
    figure(results, methods, Path(out), title, models_as_rows=True, frontier=frontier)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summary_rows(results):
    for r in results:
        sc16 = r["sc16"]["test"]["mean_tokens"]
        for rule, methods in r["selected"].items():
            for method, selected in methods.items():
                point = selected["test"]
                yield {"model": r["model"], "dataset": r["dataset"], "train_dataset": r["train_dataset"],
                       "rule": rule, "primary": rule == r["primary_rule"], "method": method,
                       "frontier_pct": 100 * r["frontier_score"][method], "accuracy_pct": 100 * point["accuracy"],
                       "mean_output_tokens": point["mean_tokens"], "token_share_of_sc16_pct": 100 * point["mean_tokens"] / sc16,
                       "mean_responses": point["mean_samples"]}


def ablation_rows(results):
    for r in results:
        scores = r["frontier_score"]
        rule = r["primary_rule"]
        selected = r["selected"][rule]
        reference = selected[FINAL]["test"]
        sc16 = r["sc16"]["test"]["mean_tokens"]
        for method in ABLATIONS:
            candidate = selected[method]["test"]
            contrast = r["contrasts"][rule][method]
            low, high = contrast["accuracy_difference_ci95"]
            yield {"model": r["model"], "dataset": r["dataset"], "rule": rule, "method": method,
                   "frontier_delta_pp": 100 * (scores[method] - scores[FINAL]),
                   "accuracy_delta_pp": 100 * (candidate["accuracy"] - reference["accuracy"]),
                   "accuracy_delta_ci_low_pp": -100 * high, "accuracy_delta_ci_high_pp": -100 * low,
                   "token_share_of_sc16_delta_pp": 100 * (candidate["mean_tokens"] - reference["mean_tokens"]) / sc16}


def ablation_figure(results, out):
    plt = pyplot()
    deltas = np.array([[100 * (r["frontier_score"][m] - r["frontier_score"][FINAL]) for r in results] for m in ABLATIONS])
    data = np.column_stack([deltas, deltas.mean(axis=1)])
    bound = max(0.1, float(np.abs(data).max()))
    fig, ax = plt.subplots(figsize=(3.5 + .72 * data.shape[1], 5.4))
    heatmap = ax.imshow(data, aspect="auto", cmap="RdBu", vmin=-bound, vmax=bound)
    columns = [f"{DATASET[r['dataset']]}\n{MODEL[r['model']]}" for r in results]
    ax.set_xticks(range(data.shape[1]), [*columns, "Mean"], rotation=35, ha="right")
    ax.set_yticks(range(len(ABLATIONS)), [ABLATION_LABELS[m] for m in ABLATIONS])
    ax.axvline(data.shape[1] - 1.5, color="white", linewidth=1.5)
    for (i, j), value in np.ndenumerate(data):
        label = f"{value:+.2f}" if abs(value) >= .005 else "0.00"
        ax.text(j, i, label, ha="center", va="center", fontsize=8,
                color="white" if abs(value) > .62 * bound else INK,
                weight="bold" if j == data.shape[1] - 1 else "normal")
    ax.set_title("Ablations of the final M2 policy", loc="left", weight="bold", pad=10)
    fig.colorbar(heatmap, ax=ax, shrink=.82, pad=.03, label="Frontier change (pp)")
    fig.tight_layout()
    save_figure(fig, out)


def report(results, output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    plot(results, output / "figures" / "accuracy_vs_tokens", methods=README_COMPARISON)
    plot(results, output / "figures" / "frontier_accuracy_vs_tokens", frontier=True, methods=README_COMPARISON)
    write_csv(output / "summary.csv", list(summary_rows(results)))
    methods = (FINAL, "M1", *HISTORY, "sc", *BASELINES)
    header = ["Method", "Frontier", "Accuracy (%)", "Output tokens (% of SC@16)"]
    lines = ["# Final study results", "", "![Accuracy vs output tokens](figures/accuracy_vs_tokens.svg)", "",
             "The table gives equal weight to each model and benchmark. Accuracy and tokens refer to the accuracy-targeted "
             "operating point. HumanEval uses MBPP dev for threshold selection. Other cells use two-fold test cross-fitting.", "",
             "| " + " | ".join(header) + " |", "|---|---:|---:|---:|"]
    for m in methods:
        scores = [r["frontier_score"][m] for r in results]
        points = [r["selected"][r["primary_rule"]][m]["test"] for r in results]
        acc = mean(p["accuracy"] for p in points)
        share = mean(p["mean_tokens"] / r["sc16"]["test"]["mean_tokens"] for p, r in zip(points, results))
        lines.append(f"| {NAMES[m]} | {100 * mean(scores):.2f} | {100 * acc:.2f} | {100 * share:.2f} |")
    lines += ["", "[Operating points and frontier scores](summary.csv) · [Per-cell results](cells/)", "",
              "## Step frontier", "", "Each step shows the best test accuracy reachable within the given output-token budget.", "",
              "![Best test accuracy within each output-token budget](figures/frontier_accuracy_vs_tokens.svg)"]
    ablation_figure(results, output / "figures" / "ablation")
    rows = list(ablation_rows(results))
    write_csv(output / "ablation.csv", rows)
    lines += ["", "## Ablations", "", "![Frontier changes](figures/ablation.svg)", "",
              "| Variant | Mean frontier change (pp) |", "|---|---:|"]
    for m, label in ABLATION_LABELS.items():
        delta = mean(r["frontier_delta_pp"] for r in rows if r["method"] == m)
        lines.append(f"| {label} | {delta:+.2f} |")
    lines += ["", "[Per-cell ablations and operating-point intervals](ablation.csv)"]
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
