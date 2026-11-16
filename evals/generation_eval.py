"""End-to-end answer quality. Needs a language model, so it is NOT part of the published results.

Run it yourself with a local model (free):

    ollama serve & ollama pull llama3.1
    SFA_LLM_ENABLED=1 python evals/generation_eval.py --data data --limit 67

For each test question it retrieves, generates, and records:
  answered            share of questions not answered with "Not found in the filing."
  numeric_match       of questions whose gold answer has a figure, share where the answer contains it
  passed_checks       share of answers whose figures and page citations all verified
  flagged_and_wrong   of answers that failed the checks, share that were in fact numerically wrong
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from common import load_pages, load_questions, split_of
from sfa.answer import NOT_FOUND, Answer, answer_stream, build_index
from sfa.verify import is_found, numbers


def numeric_match(answer: str, gold: str) -> bool | None:
    want = numbers(gold, keep_plain_small=False)
    if not want:
        return None
    got = np.array([n.value for n in numbers(answer)], dtype="float64")
    return all(is_found(n, got) for n in want)


def run(questions, pages, limit=None, **stream_kwargs) -> dict:
    rows, indexes = [], {}
    for q in questions[:limit]:
        d = q["doc_name"]
        if d not in indexes:
            indexes[d] = build_index(d, pages[d])
        out = list(answer_stream(indexes[d], q["question"], **stream_kwargs))
        final: Answer = out[-1]
        rows.append(dict(id=q["financebench_id"], answered=final.text.strip() != NOT_FOUND,
                         match=numeric_match(final.text, q["answer"]), passed=final.trusted))
    share = lambda xs: round(sum(xs) / len(xs), 4) if xs else None
    scored = [r for r in rows if r["match"] is not None and r["answered"]]
    failed = [r for r in scored if not r["passed"]]
    return dict(questions=len(rows), answered=share([r["answered"] for r in rows]),
                numeric_match=share([r["match"] for r in scored]), numeric_questions=len(scored),
                passed_checks=share([r["passed"] for r in rows]),
                flagged_and_wrong=share([not r["match"] for r in failed]), flagged=len(failed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "generation.json"))
    a = ap.parse_args()
    import os

    data = Path(a.data)
    qs = [q for q in load_questions(data) if split_of(q) == "test"]
    pages = load_pages(data, sorted({q["doc_name"] for q in qs}))
    res = run(qs, pages, a.limit)
    res.update(model=os.environ.get("SFA_LLM_MODEL", "llama3.1"), generated=time.strftime("%Y-%m-%d"))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
