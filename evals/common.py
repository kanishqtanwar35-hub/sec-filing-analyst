"""Shared loading for the evaluation scripts."""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
from pathlib import Path

logging.getLogger("faiss.loader").setLevel(logging.WARNING)

from sfa.pages import read_pages  # noqa: E402


def load_questions(data: Path) -> list[dict]:
    return [json.loads(line) for line in (data / "financebench_open_source.jsonl").read_text().splitlines() if line.strip()]


def split_of(q: dict) -> str:
    """Stable half-and-half split by question id: settings are chosen on dev, reported on test."""
    return "dev" if int(hashlib.md5(q["financebench_id"].encode()).hexdigest(), 16) % 2 == 0 else "test"


def load_pages(data: Path, docs: list[str]) -> dict[str, list[str]]:
    cache = data / "pages.pkl"
    pages = pickle.loads(cache.read_bytes()) if cache.exists() else {}
    missing = [d for d in docs if d not in pages]
    for d in missing:
        pages[d] = read_pages(data / "pdfs" / f"{d}.pdf")
    if missing:
        cache.write_bytes(pickle.dumps(pages))
    return pages


def gold_pages(q: dict) -> set[tuple[str, int]]:
    return {(e["doc_name"], int(e["evidence_page_num"])) for e in q["evidence"]}
