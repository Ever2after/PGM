"""Answer extraction and ReASC self-certainty, as in the official ReASC notebooks."""
from __future__ import annotations

import ast
import math
import re
import string

import numpy as np


def first_box(text):
    start = text.find(r"\boxed{")
    if start < 0:
        return None
    i = start + len(r"\boxed{")
    depth = 1
    body = []
    while i < len(text) and depth > 0:
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        body.append(c)
        i += 1
    return "".join(body)


def clean(text, dataset="math"):
    if dataset == "gsm8k":
        numbers = re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))
        return numbers[-1] if numbers else None
    value = first_box(text)
    if value is None:
        return ""
    return value.replace(" ", "")


def prediction(response, extracted, dataset="math"):
    """Final answer string: boxed answer in the response, else in the extraction output, else the raw extraction."""
    if dataset == "gsm8k":
        return clean(extracted.replace(" ", "").strip(), dataset)
    value = clean(response, dataset)
    if value == "":
        value = clean(extracted, dataset)
    if value == "":
        value = extracted.replace(" ", "").strip()
    return value


def choice_letter(response, choices):
    """Parse a complete final choice from a boxed answer or a final answer line."""
    box = boxed_span(response)
    if box:
        answer = box["answer"]
    else:
        lines = response.strip().splitlines()
        if not lines:
            return ""
        answer = re.sub(r"^(?:the (?:final )?answer is|(?:final )?answer\s*:)\s*", "", lines[-1].strip(), flags=re.I)
    answer = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", answer)
    answer = answer.strip().strip("$*` .()").upper()
    return answer if answer in choices else ""


_CHOICE_DECLARATION = re.compile(
    r"\b(?i:answer\s*(?:is\b|:)|corresponds\s+to\s+(?:option|choice))\s*"
    r"(?i:(?:(?:option|choice)\s+)?)\s*[*`]*\(?([A-J])\)?[*`]*"
    r"(?=[ \t]*(?:$|[.!?](?:\s|$)|,?[ \t]+(?i:because|since|as|which)\b))",
    re.MULTILINE,
)


def recover_choice_letter(response, choices):
    """Recover an explicit selection from a response the strict parser left blank."""
    candidates = [(m.start(), m[1]) for m in _CHOICE_DECLARATION.finditer(response) if m[1] in choices]
    box = boxed_span(response)
    if box:
        body = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", box["answer"]).strip()
        match = re.fullmatch(r"([A-J])[.):]\s+(?!(?i:or|and)\b).+", body)
        if match and match[1] in choices:
            candidates.append((box["box_start"], match[1]))
    return max(candidates, default=(-1, ""))[1]


def literal_answer(value):
    """Canonical, type-preserving Python literal key. Source code is never evaluated."""
    if not value or len(value) > 4096:
        return ""

    def key(obj):
        kind = type(obj).__name__
        if isinstance(obj, dict):
            return kind, tuple(sorted(((key(k), key(v)) for k, v in obj.items()), key=repr))
        if isinstance(obj, (set, frozenset)):
            return kind, tuple(sorted((key(v) for v in obj), key=repr))
        if isinstance(obj, (tuple, list)):
            return kind, tuple(key(v) for v in obj)
        return kind, repr(obj)

    try:
        return repr(key(ast.literal_eval(value.strip())))
    except (ValueError, SyntaxError, RecursionError):
        return ""


DETERMINISTIC_ANSWERS = frozenset({"choice_letter", "recovered_choice", "python_literal", "python_source", "trivia_answer"})
_TRIVIA_PUNCTUATION = str.maketrans({c: " " for c in string.punctuation + "‘’´"})


def normalize_trivia_answer(value):
    """Apply TriviaQA's official normalization before matching published aliases."""
    plain = value.lower().translate(_TRIVIA_PUNCTUATION)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", plain).split())


def trivia_answer(response):
    text = response.strip()
    if not text:
        return ""
    answers = re.findall(r"\[ANSWER\]\s*(.*?)\s*\[/ANSWER\]", text, flags=re.I | re.S)
    if answers:
        return normalize_trivia_answer(answers[-1])
    marked = re.findall(r"\[ANSWER\][ \t]*([^\n]+)", text, flags=re.I)
    final = marked[-1] if marked else text.splitlines()[-1]
    final = re.sub(r"^(?:final answer|answer)\s*:\s*", "", final, flags=re.I)
    return normalize_trivia_answer(final)


def python_source(response):
    """Extract a Python module and normalize formatting and comments without executing it."""
    blocks = re.findall(r"^[ \t]*```(?:python|py)?[ \t]*\n(.*?)^[ \t]*```[ \t]*$", response, re.M | re.S | re.I)
    for candidate in [*reversed(blocks), response]:
        try:
            module = ast.parse(candidate.strip())
            if any(isinstance(node, ast.FunctionDef) for node in module.body):
                return ast.unparse(module)
        except (SyntaxError, ValueError, RecursionError):
            continue
    return ""


def python_output(response):
    """Extract an explicitly marked literal, tolerating incomplete markup around a complete value."""
    text = response.strip()
    closed = re.findall(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.I | re.S)
    single_tag = re.search(r"(?:^|\n)[ \t]*\[ANSWER\]\s*(.*?)\s*(?:\[/?ANS[A-Z]*\]?)?$", text, flags=re.I | re.S)
    bracketed = re.search(r"(?:^|\n)[ \t]*\[ANSWER[ \t]+(.+)\][ \t]*$", text, flags=re.I)
    candidates = ([closed[-1]] if closed else []) + [m[1] for m in (single_tag, bracketed) if m]
    lines = text.splitlines()
    if lines:
        candidates.append(re.sub(r"^(?:final answer|output|answer)\s*:\s*", "", lines[-1], flags=re.I))
    for value in candidates:
        value = value.strip()
        fence = re.fullmatch(r"```(?:python|py)?[ \t]*\n(.*?)\n[ \t]*```", value, flags=re.I | re.S)
        inline = re.fullmatch(r"`([^`]+)`", value, flags=re.S)
        answer = literal_answer(fence[1] if fence else inline[1] if inline else value)
        if answer:
            return answer
    return ""


def extract_deterministic(response, question, answer_format):
    if answer_format == "python_literal":
        return python_output(response)
    if answer_format == "python_source":
        return python_source(response)
    if answer_format == "trivia_answer":
        return trivia_answer(response)
    choices = question["choices"]
    answer = choice_letter(response, choices)
    if answer_format == "recovered_choice":
        return answer or recover_choice_letter(response, choices)
    return answer


def self_certainty(top_logprobs):
    """Per-token self-certainty from the top-K log-probabilities: -log K - mean(logprob)."""
    k = len(top_logprobs)
    return -math.log(k) - sum(top_logprobs) / k


def confidence_groups(token_scores, window=128):
    """ReASC confidence: lowest and bottom-10% means of stride-1 windows of 128 tokens."""
    values = np.asarray(token_scores, dtype=np.float64)
    if not len(values):
        return {"lowest": 0., "bottom10": 0., "empty": True}
    c = np.r_[0., np.cumsum(values)]
    start = np.arange(len(values))
    end = np.minimum(start + window, len(values))
    averages = (c[end] - c[start]) / (end - start)
    count = max(1, len(averages) // 10)
    return {"lowest": float(averages.min()), "bottom10": float(np.partition(averages, count - 1)[:count].mean()), "empty": False}


def boxed_span(text):
    """Body and character spans of the last complete \\boxed{...} / \\fbox{...} answer (for teacher forcing)."""
    found = []
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        start = match.end()
        depth = 1
        i = start
        while i < len(text):
            preceding = 0
            j = i - 1
            while j >= 0 and text[j] == "\\":
                preceding += 1
                j -= 1
            if preceding % 2 == 0:
                depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                found.append({"answer": text[start:i].strip(), "box_start": match.start(), "body_start": start, "body_end": i})
                break
            i += 1
    for match in re.finditer(r"\\(?:boxed|fbox)\s+([A-Za-z0-9+\-][^$\n]*)", text):
        answer = match.group(1).strip()
        found.append({"answer": answer, "box_start": match.start(), "body_start": match.start(1),
                      "body_end": match.start(1) + len(match.group(1).rstrip())})
    return max(found, key=lambda x: x["box_start"]) if found else None
