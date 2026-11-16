"""Question in, cited and verified answer out."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from . import llm
from .chunk import Chunk, chunk_pages
from .index import FilingIndex, statement_type
from .verify import CITATION, Verdict, verify

NOT_FOUND = "Not found in the filing."
SYSTEM = f"""You answer questions about one SEC filing using only the numbered excerpts provided.
Rules:
1. Use only facts in the excerpts. If they do not contain the answer, reply exactly: {NOT_FOUND}
2. After every fact, cite the page it came from like this: [p. 61]
3. Copy figures exactly as printed, and state the units given by the table heading.
4. If you compute a figure, show the working on its own line starting with CALC:, using only
   figures printed in the excerpts. Example: CALC: (1,494 - 903) / 903 * 100 = 65.4
5. Be brief. No preamble, no advice."""


@dataclass
class Retrieved:
    chunks: list[Chunk]

    @property
    def pages(self) -> list[int]:
        seen: list[int] = []
        for c in self.chunks:
            if c.page not in seen:
                seen.append(c.page)
        return seen

    def as_prompt(self) -> str:
        # Pages are shown 1-based, the way a reader counts them in a PDF viewer.
        return "\n\n".join(f"--- Excerpt {i} [p. {c.page + 1}] ---\n{c.text}" for i, c in enumerate(self.chunks, 1))

    def text(self) -> str:
        return "\n".join(c.text for c in self.chunks)


@dataclass
class Answer:
    text: str
    verdict: Verdict
    cited_pages: list[int]
    bad_citations: list[int]
    retrieved: Retrieved = field(repr=False, default=None)

    @property
    def trusted(self) -> bool:
        return self.verdict.grounded and not self.bad_citations and (bool(self.cited_pages) or self.text.strip() == NOT_FOUND)


def build_index(doc: str, pages: list[str], embedder=None) -> FilingIndex:
    types = {(doc, i): statement_type(t) for i, t in enumerate(pages)}
    return FilingIndex(chunk_pages(doc, pages), embedder, types)


def retrieve(index: FilingIndex, question: str, k: int = 6, mode: str = "bm25") -> Retrieved:
    return Retrieved([h.chunk for h in index.search(question, k=k, mode=mode, statement_boost=1.0, bm25_weight=8.0)])


def check(text: str, retrieved: Retrieved) -> Answer:
    """Verify the figures and the citations of a finished answer."""
    cited = sorted({int(n) for m in CITATION.finditer(text) for n in re.findall(r"\d+", m.group())})
    allowed = {p + 1 for p in retrieved.pages}
    return Answer(text, verify(text, retrieved.text()), cited, [p for p in cited if p not in allowed], retrieved)


def answer_stream(index: FilingIndex, question: str, k: int = 6, mode: str = "bm25", budget=None, transport=None) -> Iterator[str | Answer]:
    """Yields text as it is generated, then one final Answer object with the checks."""
    got = retrieve(index, question, k, mode)
    if not got.chunks:
        yield NOT_FOUND
        yield check(NOT_FOUND, got)
        return
    user = f"{got.as_prompt()}\n\nQuestion: {question}"
    kwargs = {"transport": transport} if transport else {}
    parts = []
    for piece in llm.stream_chat(SYSTEM, user, budget=budget, **kwargs):
        parts.append(piece)
        yield piece
    yield check("".join(parts), got)
