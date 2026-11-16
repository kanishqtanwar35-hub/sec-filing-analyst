"""PDF to a list of page texts. Page numbers are 0-based, matching the PDF itself."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


def read_pages(pdf: str | Path) -> list[str]:
    """One string per page. Uses poppler's pdftotext when available because it keeps
    table rows on one line and is fast on 150 to 300 page filings; falls back to pypdf."""
    pdf = str(pdf)
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", pdf, "-"], capture_output=True, check=True).stdout
        pages = out.decode("utf-8", errors="ignore").split("\f")
        if pages and not pages[-1].strip():
            pages.pop()
        return pages
    from pypdf import PdfReader

    return [p.extract_text() or "" for p in PdfReader(pdf).pages]
