"""Page-level retrieval quality on FinanceBench, with an ablation of each design choice.

A question counts as a hit at k if any of the first k distinct pages returned is a page the
benchmark's annotators marked as evidence. Settings were chosen on the dev half of the
questions; the test half was run once they were frozen.

    python evals/retrieval_eval.py --data data
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

from common import gold_pages, load_pages, load_questions, split_of
from sfa import __version__
from sfa.chunk import chunk_pages
from sfa.embed import get_embedder
from sfa.index import FilingIndex, statement_type

KS = (1, 3, 5, 10)
CONFIGS = [  # name, page heading, term expansion, statement boost, mode
    ("BM25, plain chunks", False, False, 0.0, "bm25"),
    ("+ page heading on every chunk", True, False, 0.0, "bm25"),
    ("+ finance term expansion", True, True, 0.0, "bm25"),
    ("+ statement-aware ranking (default)", True, True, 1.0, "bm25"),
    ("Dense only (FAISS, WordLlama)", True, False, 0.0, "dense"),
    ("Hybrid (default BM25 fused with dense)", True, True, 1.0, "hybrid"),
]


def wilson(p: float, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def score(questions, search) -> dict:
    hits = {k: 0 for k in KS}
    rr = 0.0
    per_type: dict[str, list[int]] = {}
    for q in questions:
        gold = gold_pages(q)
        ranked: list[tuple[str, int]] = []
        for h in search(q):
            key = (h.chunk.doc, h.chunk.page)
            if key not in ranked:
                ranked.append(key)
        for k in KS:
            hits[k] += any(p in gold for p in ranked[:k])
        first = next((i + 1 for i, p in enumerate(ranked[:10]) if p in gold), None)
        rr += 1 / first if first else 0.0
        per_type.setdefault(q["question_type"], []).append(int(any(p in gold for p in ranked[:5])))
    n = len(questions)
    out = {f"recall_at_{k}": round(hits[k] / n, 4) for k in KS}
    out.update(mrr_at_10=round(rr / n, 4), questions=n, recall_at_5_ci95=wilson(hits[5] / n, n),
               recall_at_5_by_question_type={t: dict(rate=round(sum(v) / len(v), 4), n=len(v)) for t, v in sorted(per_type.items())})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results" / "retrieval.json"))
    ap.add_argument("--embedder", default="wordllama", help="'wordllama' or 'st:<sentence-transformers model name>'")
    a = ap.parse_args()
    data = Path(a.data)
    qs = load_questions(data)
    docs = sorted({q["doc_name"] for q in qs})
    pages = load_pages(data, docs)
    embedder = get_embedder(a.embedder)
    types = {(d, i): statement_type(t) for d, pg in pages.items() for i, t in enumerate(pg)}
    splits = {s: [q for q in qs if split_of(q) == s] for s in ("dev", "test")}
    n_pages = [len(pages[d]) for d in docs]
    res = dict(version=__version__, generated=time.strftime("%Y-%m-%d"), python=platform.python_version(),
               embedding_model=embedder.name,
               corpus=dict(questions=len(qs), dev=len(splits["dev"]), test=len(splits["test"]), filings=len(docs),
                           pages=sum(n_pages), median_pages_per_filing=sorted(n_pages)[len(n_pages) // 2],
                           filings_with_150_pages_or_more=sum(x >= 150 for x in n_pages)),
               single_filing={}, whole_corpus={})

    # ---- one index per filing: the question is asked of the filing it is about
    build_seconds = []
    for name, heading, expansion, boost, mode in CONFIGS:
        cache: dict[str, FilingIndex] = {}

        def search(q, cache=cache, heading=heading, expansion=expansion, boost=boost, mode=mode):
            d = q["doc_name"]
            if d not in cache:
                t0 = time.perf_counter()
                cache[d] = FilingIndex(chunk_pages(d, pages[d], heading=heading), embedder if mode != "bm25" else None, types)
                if mode == "hybrid":
                    build_seconds.append(time.perf_counter() - t0)
            return cache[d].search(q["question"], k=30, mode=mode, use_expansion=expansion, statement_boost=boost, bm25_weight=8.0)

        res["single_filing"][name] = {s: score(splits[s], search) for s in ("dev", "test")}
        print(name, res["single_filing"][name]["test"]["recall_at_5"], flush=True)

    # ---- one index over all filings: the system must also find the right filing
    chunks = [c for d in docs for c in chunk_pages(d, pages[d])]
    t0 = time.perf_counter()
    big = FilingIndex(chunks, embedder, types)
    corpus_build = time.perf_counter() - t0
    for name, mode in (("BM25 with all domain features (default)", "bm25"), ("Hybrid", "hybrid")):
        search = lambda q, mode=mode: big.search(q["question"], k=30, mode=mode, statement_boost=1.0, bm25_weight=8.0)
        res["whole_corpus"][name] = {s: score(splits[s], search) for s in ("dev", "test")}
        print("corpus", name, res["whole_corpus"][name]["test"]["recall_at_5"], flush=True)

    # ---- speed
    one = FilingIndex(chunk_pages(docs[0], pages[docs[0]]), None, types)
    t0 = time.perf_counter()
    for q in qs[:50]:
        one.search(q["question"], k=10, mode="bm25", statement_boost=1.0)
    per_query = (time.perf_counter() - t0) / 50
    res["speed"] = dict(index_one_filing_bm25_plus_dense_seconds_median=round(sorted(build_seconds)[len(build_seconds) // 2], 3),
                        query_one_filing_bm25_ms=round(per_query * 1000, 2),
                        chunks_in_whole_corpus_index=len(chunks), build_whole_corpus_index_seconds=round(corpus_build, 1),
                        note="2 vCPU container, no GPU")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
