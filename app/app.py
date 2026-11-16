"""Ask questions about an SEC filing. Answers stream in, cite pages, and have their figures checked.

    pip install -e ".[app]"
    python app/app.py

With no model configured the app still works in retrieval mode: it shows the pages most likely
to hold the answer. To generate answers, run a local model (for example `ollama serve`) and set
SFA_LLM_ENABLED=1. See SECURITY.md before pointing it at a paid endpoint.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import gradio as gr

from sfa import llm
from sfa.answer import Answer, answer_stream, build_index, retrieve
from sfa.pages import read_pages


@lru_cache(maxsize=4)
def load(path: str):
    return build_index(Path(path).stem, read_pages(path))


def sources(got) -> str:
    return "\n\n".join(f"**Page {c.page + 1}**\n```\n{c.text[:700]}\n```" for c in got.chunks[:4])


def respond(pdf, question):
    """Generator used by the UI: yields (answer, status, sources) as the answer grows."""
    if not pdf or not (question or "").strip():
        yield "", "Upload a filing and ask a question.", ""
        return
    index = load(pdf if isinstance(pdf, str) else pdf.name)
    if not llm.enabled():
        got = retrieve(index, question)
        pages = ", ".join(str(p + 1) for p in got.pages) or "none"
        yield (f"Most relevant pages: {pages}.", "Retrieval mode: no language model is configured, so no answer is written.",
               sources(got))
        return
    text = ""
    try:
        for piece in answer_stream(index, question):
            if isinstance(piece, Answer):
                flags = [piece.verdict.summary()]
                if piece.bad_citations:
                    flags.append(f"Cites page(s) {piece.bad_citations} that were not retrieved.")
                if not piece.cited_pages and not piece.trusted:
                    flags.append("No page citation given.")
                yield text, ("Checked. " if piece.trusted else "Treat with caution. ") + " ".join(flags), sources(piece.retrieved)
            else:
                text += piece
                yield text, "Writing...", ""
    except llm.BudgetExceeded as stop:
        yield text, f"Stopped by the spend guard: {stop}", ""


def build() -> gr.Blocks:
    with gr.Blocks(title="SEC Filing Analyst") as demo:
        gr.Markdown("# SEC Filing Analyst\nAnswers cite the page they come from, and every figure is checked against that page.")
        with gr.Row():
            pdf = gr.File(label="Filing (PDF)", file_types=[".pdf"], type="filepath")
            question = gr.Textbox(label="Question", placeholder="What was FY2018 capital expenditure?", lines=2)
        ask = gr.Button("Ask", variant="primary")
        answer = gr.Markdown(label="Answer")
        status = gr.Markdown()
        src = gr.Markdown()
        ask.click(respond, [pdf, question], [answer, status, src])
        question.submit(respond, [pdf, question], [answer, status, src])
    return demo


if __name__ == "__main__":
    build().launch()
