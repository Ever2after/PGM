"""results/v2: README.md (tables), summary.csv (every selected operating point), figures (accuracy vs tokens)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from pgm_asc.config import RESULTS
from pgm_asc.report.style import GRID, INK, METHOD_COLORS, PALETTE, pyplot, save_figure
from pgm_asc.utils import read_json
from pgm_asc.v2 import CONFIG
from pgm_asc.v2.model import readable

NAMES = {"sc": "SC@k", "asc": "ASC", "esc": "ESC", "reasc_offline": "ReASC-off", "reasc_online": "ReASC-on",
         "M0": "M0 (γ stop)", "M1": "M1 PGM (VOI)", "M2": "M2 +confidence", "M3": "M3 +conf +copy",
         "M1_map": "MAP answer", "M1_no_other": "−OTHER", "M1_theta_const": "θ constant", "M1_no_crp": "−CRP (flat wrong)",
         "M2_map": "M2, MAP answer", "M1_copy": "+copy (text)", "M1_copy_hidden": "+copy (hidden)", "M1_copy_perm": "+copy (permuted)",
         "M2_transition_no_diversity": "M2 + transition (final)", "M2_cluster_gain": "M2 (ridge gain)",
         "M2_cluster": "Cluster PGM (posterior stop)", "M3_cluster_transition": "M3 (trajectory + transition)",
         "M2_trajectory": "M2 + trajectory", "M2_transition": "M2 + transition (with diversity)",
         "v1_mixture": "PGM mixture", "v1_reasc_tuned": "ReASC dev-tuned", "v1_asc_tuned": "ASC dev-tuned"}
DATASET = {"math": "MATH500", "gsm8k": "GSM8K", "omnimath": "Omni-MATH", "mmlupro": "MMLU-Pro",
           "arc_challenge": "ARC-Challenge", "cruxeval_o": "CRUXEval-O",
           "openbookqa": "OpenBookQA", "mbpp_sanitized": "MBPP (sanitized)",
           "triviaqa": "TriviaQA (closed-book)", "humaneval": "HumanEval", "math_to_omnimath": "MATH → Omni-MATH"}
MODEL = {"gemma4b": "Gemma-3-4B", "qwen3b": "Qwen2.5-3B", "qwen7b": "Qwen2.5-7B", "llama8b": "Llama-3.1-8B",
         "mistral12b": "Mistral NeMo 12B"}
BASELINES = ["asc", "esc", "reasc_offline", "reasc_online"]


def cells():
    found = [read_json(p) for p in sorted((RESULTS / "v2" / "cells").glob("*.json"))]
    order = {(m, d): i for i, (m, d) in enumerate((m, d) for m in CONFIG["models"] for d in CONFIG["datasets"])}
    return sorted(found, key=lambda r: order.get((r["model"], r["dataset"]), len(order)))


def fmt_point(sel, sc):
    t = sel["test"]
    return f"{100 * t['accuracy']:.1f} / {100 * t['mean_tokens'] / sc['mean_tokens']:.0f}%"


def table_selected(rs, rule, methods):
    head = "| cell | SC16 acc | " + " | ".join(NAMES[m] for m in methods) + " |"
    lines = [head, "|" + "---|" * (len(methods) + 2)]
    for r in rs:
        sc = r["sc16"]["test"]
        row = [f"{MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]}", f"{100 * sc['accuracy']:.1f}"]
        row += [fmt_point(r["selected"][rule][m], sc) for m in methods]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def table_defaults(rs):
    methods = list(rs[0]["selected"]["default"])
    lines = ["| cell | " + " | ".join(f"{NAMES[m]}@{rs[0]['selected']['default'][m]['threshold']}" for m in methods) + " |",
             "|" + "---|" * (len(methods) + 1)]
    for r in rs:
        sc = r["sc16"]["test"]
        lines.append(f"| {MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]} | " +
                     " | ".join(fmt_point(r["selected"]["default"][m], sc) for m in methods) + " |")
    return "\n".join(lines)


def table_contrasts(rs, rule, against):
    lines = ["| cell | vs | Δacc (pp) [95% CI] | token ratio [95% CI] | McNemar p |", "|---|---|---|---|---|"]
    for r in rs:
        for m in against:
            c = r["contrasts"][rule].get(m)
            if c is None:
                continue
            lo, hi = c["accuracy_difference_ci95"]
            tl, th = c["token_ratio_ci95"]
            name = NAMES.get(m.split("@")[0], m) + ("@default" if "@" in m else "")
            lines.append(f"| {MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]} | {name} | {100 * c['accuracy_difference']:+.1f} "
                         f"[{100 * lo:+.1f}, {100 * hi:+.1f}] | {c['token_ratio']:.2f} [{tl:.2f}, {th:.2f}] | {c['mcnemar_exact_p']:.3f} |")
    return "\n".join(lines)


def table_frontier(rs, methods):
    lines = ["| cell | " + " | ".join(NAMES[m] for m in methods) + " |", "|" + "---|" * (len(methods) + 1)]
    for r in rs:
        f = r["frontier_score"]
        best = max(f[m] for m in methods)
        lines.append(f"| {MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]} | " +
                     " | ".join((f"**{100 * f[m]:.1f}**" if f[m] == best else f"{100 * f[m]:.1f}") for m in methods) + " |")
    mean = {m: np.mean([r["frontier_score"][m] for r in rs]) for m in methods}
    lines.append("| mean | " + " | ".join(f"{100 * mean[m]:.1f}" for m in methods) + " |")
    return "\n".join(lines)


def table_fits(rs):
    lines = ["| cell | arm | params | train NLL/question | fitted values |", "|---|---|---|---|---|"]
    for r in rs:
        for arm, f in r["fitted"].items():
            if arm not in ("M0", "M2", "M1_copy", "M3"):
                continue
            v = readable(f["params"])
            show = {"a": v["a"], "b": v["b"], "θ(q=.1)": v["theta(q=0.1)"], "θ(q=.9)": v["theta(q=0.9)"]}
            for k in ("b1", "b2", "s"):
                if k in v:
                    show[k] = v[k][0]
            if "rho" in v:
                show["ρ"], show["κ"] = v["rho"], v["kappa"]
            lines.append(f"| {MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]} | {arm} | {f['fit']['parameters']} | "
                         f"{f['fit']['nll_per_question']:.2f} | " + ", ".join(f"{k}={v:.2f}" for k, v in show.items()) + " |")
    return "\n".join(lines)


def figure(rs, series, path, title, *, legend_columns=None, cross_fit=True, models_as_rows=False, frontier=False,
           operating_note=None):
    plt = pyplot()
    row_key, column_key = ("model", "dataset") if models_as_rows else ("dataset", "model")
    rows = list(dict.fromkeys(r[row_key] for r in rs))
    columns = list(dict.fromkeys(r[column_key] for r in rs))
    series = [m for m in series if m != "sc"]
    methods = ["sc", *series]
    used = {METHOD_COLORS[m] for m in methods if m in METHOD_COLORS}
    remaining_colors = [c for c in PALETTE if c not in used] or list(PALETTE)
    colors = {m: METHOD_COLORS.get(m, remaining_colors[i % len(remaining_colors)]) for i, m in enumerate(methods)}
    ncol = legend_columns or min(5, len(methods))
    header = .57 + .21 * math.ceil(len(methods) / ncol)
    height = 2.8 * len(rows) + header
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(3.4 * len(columns), height), squeeze=False)
    for ax in axes.flat:
        ax.set_visible(False)
    rules = set()
    for r in rs:
        ax = axes[rows.index(r[row_key]), columns.index(r[column_key])]
        ax.set_visible(True)
        sc = r["sc16"]["test"]
        curves = r["curves"]["test"]
        operating_rule = r.get("primary_rule", "cf_accuracy" if cross_fit else "accuracy")
        rules.add(operating_rule)
        xs, ys = [], []
        for m in methods:
            if m not in curves:
                continue
            pts = curves[m]
            if frontier:
                # The frontier uses the same SC@1 anchor as the score.
                anchor = next(p for p in curves["sc"] if p["threshold"] == 1)
                pts = [*pts, anchor, {**anchor, "mean_tokens": sc["mean_tokens"] * 1.15}]
            pts = sorted(pts, key=lambda p: p["mean_tokens"])
            x = [p["mean_tokens"] / sc["mean_tokens"] for p in pts]
            y = [100 * p["accuracy"] for p in pts]
            if frontier:
                y = np.maximum.accumulate(y)
            primary = bool(series) and m == series[0]
            label = "SC@16" if m == "sc" and len(curves[m]) == 1 else NAMES.get(m, m)
            ax.plot(x, y, color=colors[m], lw=2 if primary else 1.15, label=label, zorder=3 if primary else 2,
                    drawstyle="steps-post" if frontier else "default", marker="o" if m == "sc" and not frontier else None,
                    ms=5 if len(x) == 1 else 2.5)
            xs.extend(x)
            ys.extend(y)
            selected = r["selected"].get(operating_rule, {}).get(m)
            if m != "sc" and selected:
                point = selected["test"]
                pos = point["mean_tokens"] / sc["mean_tokens"]
                acc = 100 * point["accuracy"]
                xs.append(pos)
                ys.append(acc)
                ax.plot(pos, acc, marker="D", ms=5.5, color=colors[m], markeredgecolor="white", markeredgewidth=.75, zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(min(xs) * .82, max(1.15, max(xs)))
        ax.set_ylim(min(ys) - 1, max(ys) + 1)
        ax.grid(True, color=GRID, lw=.6)
        ax.set_axisbelow(True)
        ax.set_title(f"{MODEL.get(r['model'], r['model'])} · {DATASET.get(r['dataset'], r['dataset'])}", fontsize=9, color=INK)
        ax.set_xticks([.1, .2, .3, .5, 1])
        ax.set_xticklabels(["10%", "20%", "30%", "50%", "100%"])
        ax.set_xlabel("output tokens (share of SC16)")
        ax.set_ylabel("test accuracy (%)")
    legend = {}
    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), loc="upper center", ncol=ncol, frameon=False,
               bbox_to_anchor=(.5, 1 - .48 / height), borderaxespad=0)
    selection = {frozenset({"accuracy"}): "dev", frozenset({"cf_accuracy"}): "2-fold test cross-fitting"}.get(
        frozenset(rules), "2-fold test cross-fitting (MBPP dev for HumanEval)")
    note = operating_note or f"Accuracy-targeted operating point ({selection})"
    fig.suptitle(title + f"\n◆ {note}", y=1 - .12 / height, fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 1 - header / height))
    save_figure(fig, path)


def load_all(methods=None, cells_filter=None):
    """Cell results with evaluated user methods merged in; returns (cells, names of the added methods)."""
    from pgm_asc.v2.methods import merge_into
    rs = cells()
    if cells_filter:
        rs = [r for r in rs if f"{r['model']}_{r['dataset']}" in cells_filter]
    if not rs:
        raise SystemExit("No v2 cell results; run `pgm v2 run` (or download results) first")
    return rs, merge_into(rs, NAMES, methods)


def plot(methods, out, cells_filter=None, title="accuracy vs output tokens (test)"):
    """One accuracy-token figure (PNG + SVG) with any methods: PGM arms, baselines or evaluated user methods."""
    rs, _ = load_all(None, cells_filter)
    unknown = [m for m in methods if m not in rs[0]["curves"]["test"]]
    if unknown:
        raise SystemExit(f"unknown methods {unknown}; available: {sorted(rs[0]['curves']['test'])}")
    figure(rs, list(methods), Path(out), title)
    return Path(out)


def report(methods=None):
    rs, extra = load_all(methods)
    out = RESULTS / "v2"
    primary, ladder = CONFIG["primary"], CONFIG["ladder"]
    ablations = [a for a in CONFIG["arms"] if a not in ladder]
    main = [primary] + [m for m in ladder if m != primary]
    base = ["asc", "esc", "reasc_offline", "reasc_online"] + extra
    figure(rs, [primary, "asc", "esc", "reasc_offline"] + extra, out / "figures" / "accuracy_vs_tokens", "PGM v2 (M1) vs baselines")
    figure(rs, main, out / "figures" / "ladder", "PGM v2 ladder")
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "dataset", "rule", "method", "threshold", "dev_accuracy", "dev_mean_tokens", "test_accuracy",
                    "test_mean_tokens", "test_mean_samples", "test_token_share_of_sc16", "frontier_score"])
        for r in rs:
            for rule, methods in r["selected"].items():
                for m, x in methods.items():
                    d = x.get("dev", {})
                    w.writerow([r["model"], r["dataset"], rule, m, x["threshold"], d.get("accuracy", ""), d.get("mean_tokens", ""),
                                x["test"]["accuracy"], x["test"]["mean_tokens"], x["test"]["mean_samples"],
                                x["test"]["mean_tokens"] / r["sc16"]["test"]["mean_tokens"], r["frontier_score"][m]])
    budgets = [f"budget_{b}" for b in CONFIG["selection"]["budgets"]]
    defaults = [f"{m}@default" for m in ["sc", "asc", "esc", "reasc_offline", "reasc_online"] + extra]
    text = [
        "# PGM v2 results", "",
        "Generated by `pgm v2 report` from `results/v2/cells/*.json`. Table cells: test accuracy (%) / output tokens as a share of SC16.",
        f"Primary model: **{NAMES[primary]}**. Method and protocol: `docs/METHOD.md`.", "",
        "Operating points are selected two ways, never using a question's own label: on **dev** (200 questions; easier than test "
        "on these benchmarks), and by **2-fold cross-fitting on test** (threshold chosen on one half, applied to the other).", "",
        "![accuracy vs tokens](figures/accuracy_vs_tokens.png)", "",
        "## 1. Frontier score", "",
        "Mean, over 60 budgets from SC@2 to SC16 tokens, of the best test accuracy within the budget (oracle summary, identical for every method).", "",
        table_frontier(rs, main + base + ["sc"]), "",
        "## 2. Matched accuracy: fewest tokens with accuracy ≥ SC16 − 1 pp", "",
        "### Cross-fitted on test", "", table_selected(rs, "cf_accuracy", main + base), "",
        "### Selected on dev", "", table_selected(rs, "accuracy", main + base), "",
        "### Published defaults (no tuning)", "", table_defaults(rs), "",
        f"## 3. {NAMES[primary]} against baselines (paired, question level; positive Δ = PGM better, token ratio < 1 = PGM cheaper)", "",
        "### Cross-fitted matched accuracy", "", table_contrasts(rs, "cf_accuracy", base + defaults), "",
        "### Dev-selected matched accuracy", "", table_contrasts(rs, "accuracy", base + defaults), "",
        "## 4. Is each part of the graph needed?", "",
        "![ladder](figures/ladder.png)", "",
        "Frontier score of the primary model and each variant:", "",
        table_frontier(rs, [primary] + [m for m in ladder if m != primary] + ablations), "",
        "Paired contrasts at the cross-fitted matched-accuracy point:", "",
        table_contrasts(rs, "cf_accuracy", [m for m in ladder if m != primary] + ablations), "",
        "## 5. Matched budget: best accuracy within a share of SC16 tokens (cross-fitted)", "",
    ]
    for b in budgets:
        text += [f"### {b.split('_')[1]} × SC16 tokens", "", table_selected(rs, f"cf_{b}", main + ["asc", "esc", "reasc_offline"] + extra), ""]
    text += ["## 6. Fitted parameters", "", table_fits(rs), "",
             "## 7. Calibration of the reported posterior (all test prefixes, 10-bin ECE)", "",
             "| cell | " + " | ".join(NAMES[a] for a in main) + " |", "|" + "---|" * (len(main) + 1)]
    for r in rs:
        text.append(f"| {MODEL.get(r['model'], r['model'])} {DATASET[r['dataset']]} | " +
                    " | ".join(f"{r['calibration'][a]['ece_10bin_all_prefixes']:.3f}" for a in main) + " |")
    (out / "README.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    from pgm_asc.v2.html import make_report
    make_report(out / "report.html", rs, extra)
    print(f"Wrote {out}/README.md, summary.csv, figures/, report.html")
