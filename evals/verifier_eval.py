"""How well does the number verifier separate real figures from fabricated ones?

No language model is involved. For every FinanceBench question:
  real figures   the numbers in the gold answer, checked against the gold evidence pages
  fabricated     each real figure altered three ways and checked against the same pages
                   scaled      multiplied or divided by a factor between 1.07 and 1.6
                   near miss   last significant digit changed by 1 to 3
                   transposed  two adjacent digits swapped

A good verifier accepts the real figures and rejects the fabricated ones.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import numpy as np

from common import gold_pages, load_pages, load_questions, split_of
from sfa.verify import Num, is_derivable, is_found, numbers


def fakes(n: Num, rng: random.Random) -> dict[str, Num]:
    out = {}
    f = rng.uniform(1.07, 1.6)
    out["scaled"] = Num(round(n.value * (f if rng.random() < 0.5 else 1 / f), n.decimals), n.decimals, n.percent, n.scale, n.marked, "")
    step = rng.choice([1, 2, 3]) * rng.choice([-1, 1]) * 10.0 ** (-n.decimals)
    out["near_miss"] = Num(round(abs(n.value + step), n.decimals), n.decimals, n.percent, n.scale, n.marked, "")
    digits = f"{n.value:.{n.decimals}f}"
    spots = [i for i in range(len(digits) - 1) if digits[i].isdigit() and digits[i + 1].isdigit() and digits[i] != digits[i + 1]]
    if spots:
        i = rng.choice(spots)
        swapped = float(digits[:i] + digits[i + 1] + digits[i] + digits[i + 2:])
        out["transposed"] = Num(swapped, n.decimals, n.percent, n.scale, n.marked, "")
    return {k: v for k, v in out.items() if v.value != n.value and v.value > 0}


def rate(xs: list[bool]) -> dict:
    return dict(rate=round(sum(xs) / len(xs), 4) if xs else None, n=len(xs))


def run(questions, pages) -> dict:
    real = {"extraction": {"found": [], "any": []}, "reasoning": {"found": [], "any": []}}
    fake = {k: {"found": [], "any": []} for k in ("scaled", "near_miss", "transposed")}
    for q in questions:
        ctx_text = "\n".join(pages[d][p] for d, p in sorted(gold_pages(q)) if d in pages and p < len(pages[d]))
        ctx = np.array([n.value for n in numbers(ctx_text)], dtype="float64")
        reasoning = (q.get("question_reasoning") or "")
        kind = "extraction" if q["question_type"] == "metrics-generated" and reasoning == "Information extraction" else "reasoning"
        rng = random.Random(q["financebench_id"])
        for n in numbers(q["answer"], keep_plain_small=False):
            f = is_found(n, ctx)
            real[kind]["found"].append(f)
            real[kind]["any"].append(f or is_derivable(n, ctx))
            for name, bad in fakes(n, rng).items():
                bf = is_found(bad, ctx)
                fake[name]["found"].append(bf)
                fake[name]["any"].append(bf or is_derivable(bad, ctx))
    allfake = {m: [x for k in fake for x in fake[k][m]] for m in ("found", "any")}
    return dict(
        real_figures_accepted={k: {"printed_only": rate(v["found"]), "printed_or_derivable": rate(v["any"])} for k, v in real.items()},
        fabricated_figures_rejected={
            **{k: {"printed_only": rate([not x for x in v["found"]]), "printed_or_derivable": rate([not x for x in v["any"]])} for k, v in fake.items()},
            "all": {"printed_only": rate([not x for x in allfake["found"]]), "printed_or_derivable": rate([not x for x in allfake["any"]])}},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "verifier.json"))
    a = ap.parse_args()
    data = Path(a.data)
    qs = load_questions(data)
    pages = load_pages(data, sorted({q["doc_name"] for q in qs}))
    res = {s: run([q for q in qs if s == "all" or split_of(q) == s], pages) for s in ("dev", "test", "all")}
    Path(a.out).write_text(json.dumps(res, indent=1))
    t = res["test"]
    print("test: fabricated rejected", t["fabricated_figures_rejected"]["all"])
    print("test: real accepted", t["real_figures_accepted"])
