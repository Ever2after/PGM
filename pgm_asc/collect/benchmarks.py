"""Pinned cohorts and compact replay banks for the extended benchmarks."""
from __future__ import annotations

import ast
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from string import ascii_uppercase
from unicodedata import normalize

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from pgm_asc.collect.extraction import literal_answer, normalize_trivia_answer, python_output, recover_choice_letter
from pgm_asc.collect.workspace import Workspace
from pgm_asc.config import ARTIFACTS, STUDY, cohort_path
from pgm_asc.data.bank import N_SAMPLES, SPLIT_ORDER, load_cohort
from pgm_asc.utils import digest, file_sha256, log, write_json
from pgm_asc.v2 import data_path
from pgm_asc.v2.data import load, replay_path


CODE_DATASETS = ("mbpp_sanitized", "humaneval")
EXTENDED_DATASETS = ("mmlupro", "arc_challenge", "cruxeval_o", "openbookqa", *CODE_DATASETS, "triviaqa")
SEED = 20261123
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
CRUX = ("cruxeval-org/cruxeval", "b96af0450242eb4da433032b90998f25588a5d0f")
ARC_COUNTS = {"calibration": 100, "train": 400, "dev": 200, "test": 600}
CRUX_COUNTS = {"calibration": 80, "train": 240, "dev": 80, "test": 400}
OPENBOOK = ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454")
MBPP = ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c")
TRIVIA = ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f")
HUMANEVAL = ("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544")


def download(repo, revision, file):
    return Path(hf_hub_download(repo, file, repo_type="dataset", revision=revision, cache_dir=ARTIFACTS / "hf_cache"))


def ordered(rows, source):
    return sorted(rows, key=lambda row: digest([SEED, source, row["source_id"]]))


def write_cohort(dataset, rows, metadata):
    table = pa.Table.from_pylist(rows)
    path = cohort_path(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if not pq.read_table(path).equals(table):
            raise ValueError(f"Locked cohort differs from the requested inputs: {path}")
    else:
        tmp = path.with_suffix(".tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)
    write_json(path.with_suffix(".provenance.json"), {**metadata, "seed": SEED, "sha256": file_sha256(path)})
    log("transfer-cohort", dataset=dataset, counts=metadata["counts"])


def prepare_arc():
    data, files, seen = {}, {}, set()
    for upstream in ("test", "validation", "train"):
        file = f"ARC-Challenge/{upstream}-00000-of-00001.parquet"
        path = download(*ARC, file)
        files[file] = file_sha256(path)
        rows = []
        for row in pq.read_table(path).to_pylist():
            labels, choices = row["choices"]["label"], row["choices"]["text"]
            letters = list(ascii_uppercase[:len(labels)])
            answer = letters[labels.index(row["answerKey"])]
            key = digest(" ".join(row["question"].casefold().split()))
            if key in seen:
                continue
            seen.add(key)
            options = "\n".join(f"{k}. {v}" for k, v in zip(letters, choices))
            problem = (f"{row['question']}\n\nOptions:\n{options}\n\n"
                       r"Reason briefly, then end with the selected letter in \boxed{}, for example \boxed{A}.")
            source_id = row["id"]
            rows.append({"question_id": f"arc_{digest(source_id)[:20]}", "source_id": source_id, "source_split": upstream,
                         "problem_key": key, "problem": problem, "choices": letters, "gold_answer": answer})
        data[upstream] = ordered(rows, upstream)
    start = ARC_COUNTS["calibration"]
    groups = {"calibration": data["train"][:start], "train": data["train"][start:start + ARC_COUNTS["train"]],
              "dev": data["validation"][:ARC_COUNTS["dev"]], "test": data["test"][:ARC_COUNTS["test"]]}
    if {s: len(rows) for s, rows in groups.items()} != ARC_COUNTS:
        raise ValueError("ARC does not have the planned independent splits")
    write_cohort("arc_challenge", [{"split": s, **r} for s in SPLIT_ORDER for r in groups[s]],
                 {"repo": ARC[0], "revision": ARC[1], "files": files, "counts": ARC_COUNTS})


def prepare_crux():
    path = download(*CRUX, "test.jsonl")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        answer = literal_answer(row["output"])
        if not answer:
            raise ValueError(f"Unsupported official CRUXEval output at {row['id']}")
        problem = (f"Predict the return value of the following Python function call.\n\n```python\n{row['code'].rstrip()}\n"
                   f"\nf({row['input']})\n```\n\nReason briefly, then write the return value on the final line as "
                   "[ANSWER] <Python literal> [/ANSWER]. Quote strings and preserve collection types.")
        rows.append({"question_id": f"crux_o_{row['id']}", "source_id": row["id"], "source_split": "test",
                     "problem_key": digest([row["code"].strip(), row["input"]]), "problem": problem, "gold_answer": answer})
    if len(rows) != sum(CRUX_COUNTS.values()) or len({r["problem_key"] for r in rows}) != len(rows):
        raise ValueError("CRUXEval does not match the planned disjoint cohort")
    rows = ordered(rows, "cruxeval-o")
    selected, start = [], 0
    for split, size in CRUX_COUNTS.items():
        selected.extend({"split": split, **r} for r in rows[start:start + size])
        start += size
    write_cohort("cruxeval_o", selected, {"repo": CRUX[0], "revision": CRUX[1], "counts": CRUX_COUNTS,
                                         "files": {"test.jsonl": file_sha256(path)}})


def prepare_additional(dataset):
    openbook = dataset == "openbookqa"
    source, config = (OPENBOOK, "main") if openbook else (MBPP, "sanitized")
    counts = {"calibration": 80, "train": 320, "dev": 160, "test": 500} if openbook else {
        "calibration": 30, "train": 90, "dev": 43, "test": 257}
    source_rows, files, seen = {}, {}, set()
    for upstream in ("test", "validation", "train"):
        file = f"{config}/{upstream}-00000-of-00001.parquet"
        path = download(*source, file)
        files[file] = file_sha256(path)
        records = []
        for row in pq.read_table(path).to_pylist():
            if openbook:
                choices = row["choices"]
                key = digest([" ".join(row["question_stem"].casefold().split()), sorted(choices["text"])])
                options = "\n".join(f"{letter}. {value}" for letter, value in zip(choices["label"], choices["text"]))
                problem = f"{row['question_stem']}\n\nOptions:\n{options}\n\n" + (
                    r"Reason briefly, then end with the selected letter in \boxed{}, for example \boxed{A}.")
                source_id = row["id"]
                fields = {"choices": choices["label"], "gold_answer": row["answerKey"]}
            else:
                source_id = str(row["task_id"])
                key = source_id
                assertions = row["test_list"]
                if len(assertions) < 2 or not all(isinstance(n, ast.Assert) for n in ast.parse("\n".join(assertions)).body):
                    raise ValueError(f"Invalid MBPP test cases for {source_id}")
                problem = (f"{row['prompt']}\n\nImplement the function used in this example. "
                           f"Return only the complete Python code in one code block.\n\n{assertions[0]}")
                fields = {"gold_answer": row["code"], "test_imports": row["test_imports"], "test_list": assertions}
            if key in seen:
                continue
            seen.add(key)
            records.append({"question_id": f"{dataset}_{digest(source_id)[:20]}", "source_id": source_id,
                            "source_split": upstream, "problem": problem, **fields})
        source_rows[upstream] = ordered(records, f"{dataset}/{upstream}")
    start = counts["calibration"]
    groups = {"calibration": source_rows["train"][:start], "train": source_rows["train"][start:start + counts["train"]],
              "dev": source_rows["validation"][:counts["dev"]], "test": source_rows["test"]}
    if {split: len(rows) for split, rows in groups.items()} != counts:
        raise ValueError(f"{dataset} cohort differs from its planned split sizes")
    write_cohort(dataset, [{"split": split, **row} for split in SPLIT_ORDER for row in groups[split]],
                 {"repo": source[0], "revision": source[1], "files": files, "counts": counts, "config": config})


def prepare_triviaqa():
    counts = {"calibration": 80, "train": 320, "dev": 160, "test": 500}
    files, selected, seen_ids, seen_questions = {}, {}, set(), set()
    for upstream, splits in (("validation", ("test",)), ("train", ("calibration", "train", "dev"))):
        file = f"rc.nocontext/{upstream}-00000-of-00001.parquet"
        path = download(*TRIVIA, file)
        files[file] = file_sha256(path)
        rows = pq.read_table(path, columns=["question_id", "question", "answer"]).to_pylist()
        for row in rows:
            row["source_id"] = row["question_id"]
        source = iter(ordered(rows, f"triviaqa/{upstream}"))
        for split in splits:
            cohort = []
            while len(cohort) < counts[split]:
                row = next(source)
                qid, stem, answer = row["source_id"], row["question"], row["answer"]
                key = normalize_trivia_answer(stem)
                aliases = sorted({name for name in answer["normalized_aliases"] if name})
                if not aliases or not key or qid in seen_ids or key in seen_questions:
                    continue
                seen_ids.add(qid)
                seen_questions.add(key)
                prompt = f"{stem}\n\nWrite only the short answer in the form [ANSWER] answer [/ANSWER]."
                cohort.append({"split": split, "question_id": f"triviaqa_{digest(qid)[:20]}", "source_id": qid,
                               "source_split": upstream, "problem": prompt, "gold_answer": answer["value"],
                               "aliases": aliases})
            selected[split] = cohort
    write_cohort("triviaqa", [r for split in SPLIT_ORDER for r in selected[split]],
                 {"repo": TRIVIA[0], "revision": TRIVIA[1], "files": files, "counts": counts,
                  "config": "rc.nocontext", "evaluation_source_split": "validation", "closed_book": True})


def prepare_humaneval():
    file = "openai_humaneval/test-00000-of-00001.parquet"
    path = download(*HUMANEVAL, file)
    rows = []
    for row in pq.read_table(path).to_pylist():
        qid, entry = row["task_id"], row["entry_point"]
        if not entry.isidentifier():
            raise ValueError(f"Invalid function name for {qid}")
        prompt = (f"Complete the Python function {entry} below. Return only the complete Python code in one code block, "
                  f"including the function definition and any imports.\n\n```python\n{row['prompt'].rstrip()}\n```")
        rows.append({"split": "test", "question_id": f"humaneval_{digest(qid)[:20]}", "source_id": qid,
                     "source_split": "test", "problem": prompt, "gold_answer": row["prompt"] + row["canonical_solution"],
                     "test_imports": [], "test_list": [row["test"], f"check({entry})"]})
    if len(rows) != 164 or len({row["source_id"] for row in rows}) != 164:
        raise ValueError("HumanEval test split must contain all 164 unique tasks")
    write_cohort("humaneval", ordered(rows, "humaneval/test"),
                 {"repo": HUMANEVAL[0], "revision": HUMANEVAL[1], "files": {file: file_sha256(path)},
                  "counts": {"test": len(rows)}, "policy_source": "mbpp_sanitized"})


MMLU_REPO = "TIGER-Lab/MMLU-Pro"
MMLU_REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
MMLU_SOURCE = "data/test-00000-of-00001.parquet"
MMLU_SEED = 20261122
PER_CATEGORY = {"calibration": 10, "train": 20, "dev": 10, "test": 40}


def prepare_mmlupro():
    source = hf_hub_download(MMLU_REPO, MMLU_SOURCE, repo_type="dataset", revision=MMLU_REVISION,
                             cache_dir=ARTIFACTS / "hf_cache")
    by_category = defaultdict(list)
    seen = set()
    for row in sorted(pq.read_table(source).to_pylist(), key=lambda r: r["question_id"]):
        question = row["question"].strip()
        key = digest(" ".join(normalize("NFKC", question).casefold().split()))
        if key in seen:
            continue
        seen.add(key)
        options = row["options"]
        choices = list(ascii_uppercase[:len(options)])
        gold = row["answer"]
        if not 2 <= len(choices) <= 10 or choices[row["answer_index"]] != gold:
            raise ValueError(f"Invalid choices or answer key for {row['question_id']}")
        rendered = "\n".join(f"{letter}. {option}" for letter, option in zip(choices, options))
        prompt = (f"{question}\n\nOptions:\n{rendered}\n\n"
                  r"Reason briefly, then finish with exactly one choice letter in \boxed{}, for example \boxed{A}.")
        by_category[row["category"]].append({"question_id": f"mmlupro_{row['question_id']}",
                                             "problem": prompt, "gold_answer": gold, "choices": choices,
                                             "problem_key": key, "category": row["category"], "source_split": "test",
                                             "source_id": str(row["question_id"]), "source": row["src"]})
    if len(by_category) != 14 or any(len(rows) < sum(PER_CATEGORY.values()) for rows in by_category.values()):
        raise ValueError("MMLU-Pro category coverage differs from the fixed split specification")
    ranked = {category: sorted(rows, key=lambda row: digest([MMLU_SEED, row["problem_key"]]))
              for category, rows in sorted(by_category.items())}
    selected = []
    start = 0
    for split, count in PER_CATEGORY.items():
        for rows in ranked.values():
            selected.extend({"split": split, **row} for row in rows[start:start + count])
        start += count
    table = pa.Table.from_pylist(selected)
    path = cohort_path("mmlupro")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not pq.read_table(path).equals(table):
            raise ValueError(f"Existing cohort differs from the fixed split: {path}")
    else:
        temp = path.with_suffix(".tmp")
        pq.write_table(table, temp)
        temp.replace(path)
    write_json(path.with_suffix(".provenance.json"), {"repo": MMLU_REPO, "revision": MMLU_REVISION, "source": MMLU_SOURCE,
               "source_sha256": file_sha256(source), "seed": MMLU_SEED, "per_category": PER_CATEGORY,
               "categories": list(ranked), "cohort_sha256": file_sha256(path)})
    print(f"{path}: {table.num_rows} questions across {len(ranked)} categories")

def prepare_cohort(dataset):
    if dataset not in EXTENDED_DATASETS:
        raise ValueError(f"{dataset} uses the released cohorts. Run pgm download --only cohorts.")
    builders = {"mmlupro": prepare_mmlupro, "arc_challenge": prepare_arc, "cruxeval_o": prepare_crux,
                "triviaqa": prepare_triviaqa, "humaneval": prepare_humaneval}
    if dataset in builders:
        builders[dataset]()
    else:
        prepare_additional(dataset)


def labels_for_answers(question, answers, answer_format):
    """Judge already parsed candidates against the benchmark's scoring rule."""
    if answer_format == "python_source":
        from pgm_asc.collect.code_eval import passes_tests

        return [bool(answer) and passes_tests(answer, question["test_imports"], question["test_list"]) for answer in answers]
    if answer_format == "trivia_answer":
        return [bool(answer) and answer in question["aliases"] for answer in answers]
    return [bool(answer) and answer == question["gold_answer"] for answer in answers]


def code_labels(job):
    question, sources = job
    distinct = list(dict.fromkeys(sources))
    mapped = dict(zip(distinct, labels_for_answers(question, distinct, "python_source")))
    return [mapped[source] for source in sources]


def compact_data(model, dataset, splits=SPLIT_ORDER):
    from pgm_asc.v2.data import answer_arrays

    data = {}
    answer_format = STUDY["datasets"][dataset]["answer_format"]
    for split in splits:
        questions = load_cohort(dataset, split)
        ws = Workspace(model, dataset, split)
        shape = len(questions), N_SAMPLES
        predictions, labels = np.empty(shape, dtype=object), np.zeros(shape, bool)
        tokens, features = np.zeros(shape, np.int32), np.zeros((*shape, 3), np.float32)
        counts = {"samples": predictions.size, "unparsed": 0, "recovered": 0, "truncated": 0}
        for i, q in enumerate(questions):
            qid = q["question_id"]
            if not ws.done("questions", qid):
                raise ValueError(f"Incomplete response bank at {qid}")
            for j in range(N_SAMPLES):
                response = ws.read("responses", f"{qid}__s{j:03d}")
                if (response["question_id"], response["sample_index"]) != (qid, j):
                    raise ValueError(f"Unexpected response identity at {qid}/{j}")
                original = response["prediction"]
                answer = original
                if not original and dataset == "cruxeval_o":
                    answer = python_output(response["text"])
                if not original and dataset == "mmlupro":
                    answer = recover_choice_letter(response["text"], q["choices"])
                predictions[i, j] = answer
                body = response["generated_token_count"]
                tokens[i, j] = body + sum(response[f"extraction_{p}"]["output_tokens"] for p in ("inline", "final"))
                features[i, j] = response["bottom10_confidence"], response["lowest_confidence"], np.log1p(body)
                counts["unparsed"] += not answer
                counts["recovered"] += bool(answer and not original)
                counts["truncated"] += bool(response["truncated"])
            if dataset not in CODE_DATASETS:
                labels[i] = labels_for_answers(q, predictions[i], answer_format)
        if dataset in CODE_DATASETS:
            log("transfer-judging", model=model, dataset=dataset, split=split, samples=predictions.size)
            with ThreadPoolExecutor(max_workers=12) as pool:
                labels[:] = list(pool.map(code_labels, zip(questions, predictions)))
        data[split] = {"question_id": np.array([q["question_id"] for q in questions]), **answer_arrays(predictions, labels),
                       "tokens": tokens, "raw_correct": labels, "x": features}
        log("transfer-packed", model=model, dataset=dataset, split=split, correct=int(labels.sum()), **counts)
    return data

def prepare_replay(model, dataset):
    """Pack deterministic benchmark workspaces into the CPU study input."""
    if dataset not in EXTENDED_DATASETS:
        raise ValueError(f"{dataset} uses pgm v2 prepare.")
    if dataset == "humaneval":
        data = load(model, "mbpp_sanitized", path=replay_path(model, "mbpp_sanitized"))
        data.update(compact_data(model, dataset, splits=("test",)))
    else:
        data = compact_data(model, dataset)
    path = data_path(model, dataset)
    if dataset == "mmlupro":
        path = path.parent / "standardized" / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **{f"{s}.{k}": v for s, arrays in data.items() for k, v in arrays.items()})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
