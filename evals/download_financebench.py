"""Fetch the FinanceBench open-source questions and the filings they refer to.

FinanceBench (Islam et al., 2023, https://github.com/patronus-ai/financebench) is used here for
evaluation only and is not redistributed in this repository. Check its terms before any other use.

    python evals/download_financebench.py --out data
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"


def fetch(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=180) as r:
            dest.write_bytes(r.read())
        return True
    except Exception as exc:
        print("failed", url, exc)
        return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    out = Path(ap.parse_args().out)
    fetch(f"{BASE}/data/financebench_open_source.jsonl", out / "financebench_open_source.jsonl")
    docs = sorted({json.loads(l)["doc_name"] for l in (out / "financebench_open_source.jsonl").read_text().splitlines() if l.strip()})
    with ThreadPoolExecutor(6) as ex:
        ok = list(ex.map(lambda d: fetch(f"{BASE}/pdfs/{d}.pdf", out / "pdfs" / f"{d}.pdf"), docs))
    print(f"{sum(ok)} of {len(docs)} filings ready in {out / 'pdfs'}")
