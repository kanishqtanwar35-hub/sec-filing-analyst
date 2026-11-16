# Results

_Measured 2026-11-16 on FinanceBench: 150 analyst questions over 84 real filings (12,013 pages; median 130 pages, 34 filings of 150 pages or more). Settings were chosen on 83 questions; the tables report the other 67, run once. Embedding model: wordllama-l2-supercat-256._

**Finding the right page inside one filing** (a hit means an annotated evidence page is among the first k pages returned)

| Retriever | Recall@1 | Recall@3 | Recall@5 (95% CI) | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25, plain chunks | 11.9% | 37.3% | 44.8% (33.5% to 56.6%) | 52.2% | 0.264 |
| + page heading on every chunk | 11.9% | 32.8% | 43.3% (32.1% to 55.2%) | 58.2% | 0.263 |
| + finance term expansion | 31.3% | 55.2% | 64.2% (52.2% to 74.6%) | 80.6% | 0.464 |
| **+ statement-aware ranking (default)** | 50.7% | 73.1% | 76.1% (64.7% to 84.7%) | 85.1% | 0.633 |
| Dense only (FAISS, WordLlama) | 10.4% | 20.9% | 26.9% (17.7% to 38.5%) | 32.8% | 0.164 |
| Hybrid (default BM25 fused with dense) | 28.4% | 67.2% | 76.1% (64.7% to 84.7%) | 83.6% | 0.481 |

Recall@5 of the default retriever by question type: domain-relevant 65.0% (n=20), metrics-generated 95.2% (n=21), novel-generated 69.2% (n=26).

**Searching all 84 filings at once** (the system must also pick the right filing): Recall@5 26.9%, Recall@10 35.8%. This setting is not solved here; see Limitations.

**Number verifier** (no model involved; real figures come from gold answers, fabricated ones are those figures altered)

| Check | Fabricated figures rejected | n |
|---|---|---|
| Scaled by 1.07x to 1.6x | 88.5% | 61 |
| Last digit changed | 83.9% | 62 |
| Two digits swapped | 91.3% | 46 |
| **All fabricated figures** | 87.6% | 169 |

- True figures accepted, for answers that quote a printed figure: 83.3% on the test half (n=6), 92.9% over all questions (n=14). The sample is small.
- Rejected design, kept for the record: also accepting any figure that equals a ratio, change, difference or sum of two printed numbers rejected only 26.6% of fabricated figures. Computed figures must show their working instead.

**Speed** (2 vCPU container, no GPU): index one filing in 0.55 s (median), answer a retrieval query in 4.3 ms.

**Written answers: not measured yet.** Scoring generated answers needs a language model, and none was available where these results were produced. `evals/generation_eval.py` runs that evaluation against a local model at no cost; its results will appear here.
