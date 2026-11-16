"""Build the README results section from the JSON files the evaluations wrote,
so the write-up cannot drift from what was measured."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
pct = lambda x: f"{100 * x:.1f}%"
DEFAULT = "+ statement-aware ranking (default)"


def render(r: dict, v: dict, g: dict | None) -> str:
    c = r["corpus"]
    out = [f"_Measured {r['generated']} on FinanceBench: {c['questions']} analyst questions over {c['filings']} real filings "
           f"({c['pages']:,} pages; median {c['median_pages_per_filing']} pages, {c['filings_with_150_pages_or_more']} filings of 150 pages or more). "
           f"Settings were chosen on {c['dev']} questions; the tables report the other {c['test']}, run once. "
           f"Embedding model: {r['embedding_model']}._", ""]
    out += ["**Finding the right page inside one filing** (a hit means an annotated evidence page is among the first k pages returned)", "",
            "| Retriever | Recall@1 | Recall@3 | Recall@5 (95% CI) | Recall@10 | MRR@10 |", "|---|---|---|---|---|---|"]
    for name, s in r["single_filing"].items():
        t = s["test"]
        lo, hi = t["recall_at_5_ci95"]
        label = f"**{name}**" if name == DEFAULT else name
        out.append(f"| {label} | {pct(t['recall_at_1'])} | {pct(t['recall_at_3'])} | {pct(t['recall_at_5'])} ({pct(lo)} to {pct(hi)}) | "
                   f"{pct(t['recall_at_10'])} | {t['mrr_at_10']:.3f} |")
    by = r["single_filing"][DEFAULT]["test"]["recall_at_5_by_question_type"]
    out += ["", "Recall@5 of the default retriever by question type: " +
            ", ".join(f"{k} {pct(x['rate'])} (n={x['n']})" for k, x in by.items()) + ".", ""]
    wc = r["whole_corpus"]["BM25 with all domain features (default)"]["test"]
    out += [f"**Searching all {c['filings']} filings at once** (the system must also pick the right filing): Recall@5 {pct(wc['recall_at_5'])}, "
            f"Recall@10 {pct(wc['recall_at_10'])}. This setting is not solved here; see Limitations.", ""]
    t = v["test"]
    fr, ra = t["fabricated_figures_rejected"], t["real_figures_accepted"]
    out += ["**Number verifier** (no model involved; real figures come from gold answers, fabricated ones are those figures altered)", "",
            "| Check | Fabricated figures rejected | n |", "|---|---|---|"]
    for k, label in (("scaled", "Scaled by 1.07x to 1.6x"), ("near_miss", "Last digit changed"), ("transposed", "Two digits swapped"), ("all", "**All fabricated figures**")):
        out.append(f"| {label} | {pct(fr[k]['printed_only']['rate'])} | {fr[k]['printed_only']['n']} |")
    ex, allx = ra["extraction"]["printed_only"], v["all"]["real_figures_accepted"]["extraction"]["printed_only"]
    out += ["", f"- True figures accepted, for answers that quote a printed figure: {pct(ex['rate'])} on the test half (n={ex['n']}), "
            f"{pct(allx['rate'])} over all questions (n={allx['n']}). The sample is small.",
            f"- Rejected design, kept for the record: also accepting any figure that equals a ratio, change, difference or sum of two printed "
            f"numbers rejected only {pct(fr['all']['printed_or_derivable']['rate'])} of fabricated figures. Computed figures must show their working instead."]
    sp = r["speed"]
    out += ["", f"**Speed** ({sp['note']}): index one filing in {sp['index_one_filing_bm25_plus_dense_seconds_median']:.2f} s (median), "
            f"answer a retrieval query in {sp['query_one_filing_bm25_ms']:.1f} ms.", ""]
    if g:
        out += [f"**Written answers** (model: {g['model']}, {g['questions']} test questions, measured {g['generated']}): answered {pct(g['answered'])}, "
                f"figure matches gold {pct(g['numeric_match'])} (n={g['numeric_questions']}), passed all checks {pct(g['passed_checks'])}."]
    else:
        out += ["**Written answers: not measured yet.** Scoring generated answers needs a language model, and none was available where these "
                "results were produced. `evals/generation_eval.py` runs that evaluation against a local model at no cost; its results will appear here."]
    return "\n".join(out)


if __name__ == "__main__":
    res = HERE / "results"
    gen = res / "generation.json"
    block = render(json.loads((res / "retrieval.json").read_text()), json.loads((res / "verifier.json").read_text()),
                   json.loads(gen.read_text()) if gen.exists() else None)
    (res / "RESULTS.md").write_text("# Results\n\n" + block + "\n")
    readme = ROOT / "README.md"
    if readme.exists():
        readme.write_text(re.sub(r"(<!-- results:start -->).*?(<!-- results:end -->)",
                                 lambda m: m.group(1) + "\n" + block + "\n" + m.group(2), readme.read_text(), flags=re.S))
    print(block)
