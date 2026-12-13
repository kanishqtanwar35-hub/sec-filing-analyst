"""Retrieval over one filing or a whole corpus: BM25, dense (FAISS) and a hybrid of the two."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import faiss
from langchain_core.embeddings import Embeddings
from rank_bm25 import BM25Okapi

from .chunk import Chunk

_TOKEN = re.compile(r"[a-z]+(?:&[a-z]+)?|\d+(?:[.,]\d+)*")
STOP = frozenset("a an and are as at be by for from has have in is it its of on or that the this to was were what which with "
                 "you your their they give please answer question following based using shown details relying response".split())

# Analysts ask for a metric by its textbook name; filings print the line items it is built from.
# These expansions come from standard accounting definitions, not from the test questions.
FINANCE_TERMS = {
    "capital expenditure": "purchases of property plant and equipment additions capital expenditures",
    "capex": "purchases of property plant and equipment additions capital expenditures",
    "pp&e": "property plant and equipment net",
    "ppne": "property plant and equipment net",
    "fixed asset": "property plant and equipment net",
    "working capital": "total current assets total current liabilities",
    "quick ratio": "cash and cash equivalents marketable securities accounts receivable total current liabilities",
    "current ratio": "total current assets total current liabilities",
    "days payable": "accounts payable cost of goods sold cost of sales inventories",
    "dpo": "accounts payable cost of goods sold cost of sales inventories",
    "days sales outstanding": "accounts receivable net revenue net sales",
    "dso": "accounts receivable net revenue net sales",
    "inventory turnover": "inventories cost of goods sold cost of sales",
    "cogs": "cost of goods sold cost of sales cost of revenue",
    "cost of goods sold": "cost of sales cost of revenue cost of products sold",
    "gross margin": "gross profit cost of sales net sales revenue",
    "operating margin": "operating income income from operations net sales revenue",
    "operating income": "income from operations operating profit",
    "ebitda": "operating income depreciation and amortization",
    "d&a": "depreciation and amortization",
    "sg&a": "selling general and administrative expenses",
    "net income": "net earnings net income attributable",
    "revenue": "net sales total revenues net revenue",
    "effective tax rate": "provision for income taxes income before income taxes",
    "dividend payout": "dividends paid cash dividends net income",
    "free cash flow": "net cash provided by operating activities purchases of property plant and equipment",
    "return on assets": "net income total assets",
    "roa": "net income total assets",
    "asset turnover": "net sales revenue total assets",
    "interest coverage": "interest expense operating income",
    "accounts receivable": "receivables net trade",
    "long-term debt": "long term debt borrowings notes payable",
    "balance sheet": "consolidated balance sheets statement of financial position total assets total liabilities",
    "statement of financial position": "consolidated balance sheets total assets total liabilities",
    "income statement": "consolidated statements of operations statements of income statements of earnings",
    "p&l": "consolidated statements of operations statements of income statements of earnings",
    "cash flow statement": "consolidated statements of cash flows operating investing financing activities",
    # Wording used in Indian (Ind AS / Schedule III) annual reports.
    "statement of profit and loss": "revenue from operations total income total expenses profit before tax profit for the year",
    "trade receivable": "accounts receivable debtors",
    "trade payable": "accounts payable creditors micro enterprises small enterprises",
    "finance cost": "interest expense borrowing costs",
    "statement of cash flows": "consolidated statements of cash flows operating investing financing activities",
}


# Which primary statement a metric lives on. Used to prefer the statement page itself over
# the many pages of discussion that mention the same words.
STATEMENT_TITLES = {
    "cash_flow": re.compile(r"statements? of (consolidated )?cash flows?|cash flows? statements?", re.I),
    "balance_sheet": re.compile(r"balance sheets?|statements? of (consolidated )?financial (position|condition)", re.I),
    "income": re.compile(r"statements? of (consolidated )?(operations|income|earnings|profit (and|&) loss)\b(?! and comprehensive)|income statements?|profit (and|&) loss (statement|account)", re.I),
}
STATEMENT_CUES = {
    "cash_flow": ["cash flow statement", "statement of cash flows", "cash flows", "capital expenditure", "capex", "free cash flow",
                  "dividend", "depreciation and amortization", "d&a", "share repurchase", "ebitda"],
    "balance_sheet": ["balance sheet", "statement of financial position", "working capital", "quick ratio", "current ratio",
                      "total assets", "pp&e", "ppne", "fixed asset", "inventory", "inventories", "accounts receivable",
                      "accounts payable", "trade receivable", "trade payable", "days payable", "dpo", "dso", "return on assets", "roa", "asset turnover", "current liabilities"],
    "income": ["income statement", "p&l", "profit and loss", "finance cost", "statement of income", "statement of operations", "revenue", "net sales", "net income",
               "cogs", "cost of goods sold", "gross margin", "gross profit", "operating income", "operating margin", "sg&a",
               "ebitda", "earnings per share", "eps", "effective tax rate", "asset turnover", "return on assets", "roa",
               "days payable", "dpo", "inventory turnover", "interest coverage", "dividend payout"],
}


def statement_type(page_text: str) -> str | None:
    """Is this page one of the three primary statements? Needs the title near the top and a table's worth of numbers."""
    head = " ".join(page_text.split()[:60])
    if len(re.findall(r"\d[\d,]{2,}", page_text)) < 40:
        return None
    for name, rx in STATEMENT_TITLES.items():
        if rx.search(head):
            return name
    return None


def wanted_statements(question: str) -> set[str]:
    q = question.lower()
    return {name for name, cues in STATEMENT_CUES.items() if any(re.search(rf"(?<![a-z]){re.escape(c)}", q) for c in cues)}


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


def expand(question: str) -> str:
    q = question.lower()
    extra = [v for k, v in FINANCE_TERMS.items() if re.search(rf"(?<![a-z]){re.escape(k)}", q)]
    return question + " " + " ".join(extra) if extra else question


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


class FilingIndex:
    """BM25 and FAISS over the same chunks. `search` returns chunks best first."""

    def __init__(self, chunks: list[Chunk], embedder: Embeddings | None = None,
                 page_types: dict[tuple[str, int], str | None] | None = None):
        self.chunks = chunks
        types = page_types or {}
        self.types = [types.get((c.doc, c.page)) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None
        self.embedder = embedder
        self.store = None
        if embedder is not None and chunks:
            vecs = embedder.embed_array([c.text for c in chunks])   # unit length, so inner product = cosine
            self.store = faiss.IndexFlatIP(vecs.shape[1])
            self.store.add(vecs)

    def _bm25(self, question: str, k: int, use_expansion: bool, statement_boost: float = 0.0) -> list[int]:
        scores = self.bm25.get_scores(tokenize(expand(question) if use_expansion else question))
        if statement_boost:
            want = wanted_statements(question)
            if want:
                scores = scores * np.array([1.0 + statement_boost if t in want else 1.0 for t in self.types])
        order = np.argsort(-scores)[:k]
        return [int(i) for i in order if scores[i] > 0]

    def _dense(self, question: str, k: int) -> list[int]:
        vec = self.embedder.embed_array([question])
        _, ids = self.store.search(vec, min(k, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def search(self, question: str, k: int = 10, mode: str = "hybrid", use_expansion: bool = True,
               pool: int = 50, rrf_k: int = 60, bm25_weight: float = 1.0, statement_boost: float = 0.0) -> list[Hit]:
        if not self.chunks:
            return []
        if mode == "bm25":
            ranked = self._bm25(question, k, use_expansion, statement_boost)
        elif mode == "dense":
            ranked = self._dense(question, k)
        else:  # reciprocal rank fusion of the two lists
            fused: dict[int, float] = {}
            for weight, lst in ((bm25_weight, self._bm25(question, pool, use_expansion, statement_boost)), (1.0, self._dense(question, pool))):
                for r, i in enumerate(lst):
                    fused[i] = fused.get(i, 0.0) + weight / (rrf_k + r + 1)
            ranked = sorted(fused, key=lambda i: -fused[i])[:k]
        return [Hit(self.chunks[i], 0.0, r + 1) for r, i in enumerate(ranked)]
