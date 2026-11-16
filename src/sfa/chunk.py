"""Page-aware chunking: every chunk remembers the page it came from, so answers can cite it."""
from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass(frozen=True)
class Chunk:
    doc: str
    page: int      # 0-based page in the PDF
    text: str


def page_heading(text: str, lines: int = 3, width: int = 160) -> str:
    """The first few non-empty lines of a page: usually the statement title and its units."""
    head = [" ".join(ln.split()) for ln in text.splitlines() if ln.strip()][:lines]
    return " | ".join(h[:width] for h in head)


def chunk_pages(doc: str, pages: list[str], size: int = 1200, overlap: int = 200, heading: bool = True) -> list[Chunk]:
    """Split each page separately. A chunk never crosses a page, which keeps the citation exact.
    With `heading`, later chunks of a page are prefixed with the page's opening lines, so a row
    half way down a cash flow statement still carries the words "Statement of Cash Flows"."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", " ", ""])
    out = []
    for i, text in enumerate(pages):
        text = text.strip()
        if not text:
            continue
        pieces = [text] if len(text) <= size else splitter.split_text(text)
        head = page_heading(text) if heading and len(pieces) > 1 else ""
        for n, piece in enumerate(pieces):
            if piece.strip():
                out.append(Chunk(doc, i, f"[{head}]\n{piece}" if head and n > 0 else piece))
    return out
