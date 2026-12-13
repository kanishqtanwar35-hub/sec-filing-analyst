# SEC Filing Analyst

Ask a question about a 150 to 300 page SEC filing and get an answer that cites the page it came
from, with every figure checked against that page before it is shown.

Most filing chatbots stop at "retrieve some chunks and ask a model nicely not to make things up".
A prompt can discourage an invented number; it cannot rule one out. This project treats that as an
engineering problem with two measurable parts:

1. **Find the right page.** If the cash flow statement is not retrieved, no model can answer a
   capex question correctly.
2. **Check the answer after it is written.** Every figure must be printed on a cited page, or come
   from a calculation whose inputs are printed and whose arithmetic is right. Otherwise the answer
   is flagged and the figure is named.

Both parts run with no language model, so both are measured exactly, on a public benchmark.

## For CA firms

| Pain point | What this does |
|---|---|
| Paging through a 200-page report for one line item or note | Lists the pages most likely to hold it |
| Ctrl+F fails because the report uses different words | Searches with accounting synonyms |
| AI-written commentary contains wrong figures | Checks every figure against the page and names any it cannot find |
| Ratios that cannot be traced | Requires printed inputs and correct arithmetic |
| Unpublished accounts going into a public chatbot | Runs on your own computer |

Use it for analytical review, peer comparison, and clients with a US listing or US parent.
The default page finder runs on your own computer with no API key. Indian number formats and Ind AS statement names are
supported and unit tested, but accuracy on Indian annual reports has not been measured.
**[Read the CA firm guide](docs/ca-firm-guide.md)** for a worked example, how to use it, its limits, and confidentiality.

## How it works

```mermaid
flowchart LR
    A[Filing PDF] --> B[Page texts]
    B --> C[Page-aware chunks<br/>with page heading]
    C --> D[BM25 + FAISS index]
    Q[Question] --> E[Finance term expansion<br/>+ statement-aware ranking]
    D --> E
    E --> F[Top pages]
    F --> G[Model writes answer<br/>streamed, with page citations]
    G --> H{Every figure printed<br/>or calculated from<br/>printed figures?}
    F --> H
    H -- yes --> I[Shown as checked]
    H -- no --> J[Shown with a warning<br/>naming the figure]
```

- **Page-aware chunks.** A chunk never crosses a page, so a citation is exact. Later chunks of a
  page carry the page's opening lines, so a row half way down a statement still says which
  statement it belongs to.
- **Finance term expansion.** Analysts ask for "capital expenditure"; the filing prints "purchases
  of property, plant and equipment". About 40 textbook definitions bridge that gap.
- **Statement-aware ranking.** Pages are classified as income statement, balance sheet or cash flow
  statement from their title and number density. A question about a metric that lives on a
  statement prefers the statement itself over the many pages that merely discuss it.
- **Number verifier.** Reads every figure in the answer, ignoring years and form numbers, and looks
  for it in the retrieved pages, allowing for units (1,577 in a table headed "millions" supports
  "$1.58 billion"). Computed figures need a `CALC:` line; the verifier checks that each input is
  printed and re-does the arithmetic with a parser that accepts arithmetic only.
- **Citation check.** A cited page must be one that was actually retrieved.
- **Streaming app.** Gradio interface; the answer streams in and the check result follows. With no
  model configured it runs in retrieval mode and shows the most relevant pages.

## Results

<!-- results:start -->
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
<!-- results:end -->

### What the numbers show

- **Domain knowledge beat embeddings here.** Plain BM25 finds the evidence page in its top five for
  under half the questions. Term expansion and statement-aware ranking, about 80 lines of
  accounting knowledge, take that to roughly three quarters. The dense retriever on its own is far
  behind, and fusing it with BM25 does not improve the top five.
- **That dense result is about this embedding model, not about dense retrieval.** WordLlama is a
  small static model chosen because it runs anywhere with no GPU. A transformer encoder would very
  likely do better; I could not measure one in the environment these results were produced in, so
  I make no claim. `--embedder st:<model>` is there to run that comparison.
- **Putting the page heading on every chunk did not help by itself** on the test half, although it
  did on the dev half. It is kept because statement-aware ranking builds on it, and the table shows
  the honest step-by-step effect.
- **Metric questions are nearly solved; open-ended ones are not.** The by-type line shows where the
  remaining misses are.
- **The verifier is a strong filter, not a proof.** It rejects most fabricated figures. The ones it
  misses are fabrications that happen to equal some other number printed on the same pages, which
  a page with hundreds of figures makes possible.
- **A tempting shortcut failed, measurably.** Accepting any figure that can be derived from two
  printed numbers let most fabricated figures through, so computed figures must show their working.

## Limitations

- **Written-answer quality is not measured.** Faithfulness, answer correctness and Ragas-style
  scores all need a language model as generator or judge. The evaluation script is included and
  tested with a stand-in model; the numbers have to be produced by running it.
- **Searching across all filings at once is weak.** Nothing here routes a question to the right
  filing by company and year first. That is the obvious next step.
- **One benchmark, 150 questions, 67 in the test half.** The intervals are wide. The dev and test
  halves are a random split of the same question set, so they share its style.
- **The term list and statement cues were written by me from standard accounting definitions,**
  then tuned on the dev half. They cover US-GAAP wording; a few Ind AS terms
  were added later and are not benchmarked. Other IFRS filings would need additions.
- **The verifier checks figures, not sentences.** A correct number attached to the wrong line item
  ("net income was 1,577" when 1,577 is capex) passes.
- **The show-your-working check has unit tests but no benchmark number,** because exercising it end
  to end needs a model to write the calculations.
- **True-figure acceptance is measured on very few answers,** since most benchmark answers are
  computed, not quoted.
- Scanned filings are not handled; the text layer of the PDF is used as is.

## Run it

```bash
pip install -e ".[dev,app]"
sudo apt-get install poppler-utils        # optional: faster, layout-preserving text extraction

python evals/download_financebench.py --out data     # about 400 MB of public filings
python evals/retrieval_eval.py --data data           # a few minutes on a laptop
python evals/verifier_eval.py --data data
python evals/render_results.py                       # refresh the tables above

python app/app.py                                    # retrieval mode, no model needed
pytest -q
```

To get written answers, run a local model and turn generation on:

```bash
ollama serve & ollama pull llama3.1
SFA_LLM_ENABLED=1 python app/app.py
SFA_LLM_ENABLED=1 python evals/generation_eval.py --data data
```

## Layout

```
src/sfa/
  pages.py     PDF -> page texts
  chunk.py     page-aware chunks with headings
  embed.py     embedding back ends (LangChain Embeddings interface)
  index.py     BM25, FAISS, hybrid fusion, term expansion, statement-aware ranking
  verify.py    figure and calculation checks
  answer.py    prompt, streaming answer, citation check
  llm.py       streaming client with spend caps (off by default)
app/           Gradio app
docs/          guide for CA firms
evals/         benchmark download, retrieval, verifier and generation evaluations, results
tests/         50 tests on an invented filing; no network or benchmark data needed
scripts/       secret scanner and pre-commit hook
```

## Cost and security

No API key is required and none was used for the results. Generation is off by default, points at
a local model unless told otherwise, and enforces a call cap and a monthly spend cap before any
request is sent. Details are in [SECURITY.md](SECURITY.md).

## Data and credit

Evaluation uses [FinanceBench](https://github.com/patronus-ai/financebench) (Islam et al., 2023).
The questions and filings are downloaded by a script and are not redistributed here.

## Licence

MIT
