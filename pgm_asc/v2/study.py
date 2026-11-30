"""Reproduce the final study and historical PGM alternatives on frozen banks."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context

from pgm_asc.config import ARTIFACTS, RESULTS
from pgm_asc.utils import file_sha256, log, read_json, write_json
from pgm_asc.v2 import CONFIG, baselines as B
from pgm_asc.v2.cluster_policy import ABLATIONS, FINAL, FINAL_POLICY, HISTORY, evaluate
from pgm_asc.v2.data import load, replay_path
from pgm_asc.v2.model import Spec, fit, to_json, transforms
from pgm_asc.v2.run import SPLITS, arm_family, load_traces, predict_trace, score_families, traces_path, x_index


MODELS = ("llama8b", "qwen7b")
DATASETS = ("math", "omnimath", "openbookqa", "mbpp_sanitized", "humaneval", "triviaqa")
OUTPUT = RESULTS / "final"


def m1_families(model, dataset, data, input_sha256):
    spec = Spec.of("M1")
    compact = dataset in CONFIG["datasets"] or dataset == "mmlupro"
    path = traces_path(model, dataset)
    manifest = ARTIFACTS / "manifest.json"
    if dataset in CONFIG["datasets"] and path.is_file() and manifest.is_file():
        released = read_json(manifest)["files"]
        input_entry = released.get(f"v2/{path.name}", {})
        trace_entry = released.get(f"v2/traces/{path.name}", {})
        if input_entry.get("sha256") == input_sha256 and trace_entry.get("sha256") == file_sha256(path):
            saved = load_traces(model, dataset, arms=("M1",), path=path)
            if all(("M1", s) in saved for s in SPLITS):
                return {s: arm_family(saved["M1", s], spec) for s in SPLITS}, {"source": "released trace"}

    train = data["train"]
    tf = transforms(train, spec, x_index())
    params, summary = fit(train, spec, tf)
    families = {s: arm_family(predict_trace(params, spec, data[s], tf, f"M1/{s}", compact=compact), spec)
                for s in SPLITS}
    return families, {"params": to_json(params), "transforms": tf, "fit": summary}


def run_cell(cell, *, output=OUTPUT):
    model, dataset = cell
    path = replay_path(model, dataset)
    input_sha256 = file_sha256(path)
    data = load(model, dataset, path=path)
    methods, fitted = evaluate(data, {FINAL: FINAL_POLICY, **HISTORY, **ABLATIONS})
    m1, fitted["M1"] = m1_families(model, dataset, data, input_sha256)
    families = {s: {**B.families(data, s, valid_only=True), "M1": m1[s], **methods[s]} for s in SPLITS}
    result = score_families(data, families, B.DEFAULTS, FINAL)
    result.update(model=model, dataset=dataset, fitted=fitted, input_sha256=input_sha256,
                  questions={s: len(arrays["ids"]) for s, arrays in data.items()},
                  primary_rule="accuracy" if dataset == "humaneval" else "cf_accuracy",
                  train_dataset="mbpp_sanitized" if dataset == "humaneval" else dataset,
                  baseline_votes="Parsed answers only")
    write_json(output / "cells" / f"{model}_{dataset}.json", result)
    log("study-cell", model=model, dataset=dataset, frontier=result["frontier_score"][FINAL])
    return result


def run(models=MODELS, datasets=DATASETS, *, workers=6, output=OUTPUT):
    cells = [(m, d) for m in models for d in datasets]
    inputs = [replay_path(*cell) for cell in cells]
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise SystemExit("Missing compact replay inputs:\n  " + "\n  ".join(str(path) for path in missing)
                         + "\nSee docs/DATA.md for input sources and preparation.")
    job = partial(run_cell, output=output)
    if workers == 1:
        return [job(cell) for cell in cells]
    with ProcessPoolExecutor(max_workers=min(workers, len(cells)), mp_context=get_context("spawn")) as pool:
        return list(pool.map(job, cells))
