from sfa.answer import build_index, retrieve
from sfa.chunk import chunk_pages, page_heading
from sfa.embed import get_embedder
from sfa.index import FilingIndex, expand, statement_type, tokenize, wanted_statements

CAPEX_Q = "What is the FY2018 capital expenditure amount? Use the cash flow statement."


def test_chunks_never_cross_a_page_and_later_chunks_carry_the_heading(filing):
    chunks = chunk_pages("acme", filing, size=400, overlap=50)
    assert {c.page for c in chunks} == set(range(len(filing)))
    cash = [c for c in chunks if c.page == 10]
    assert len(cash) > 1 and all("Statements of Cash Flows" in c.text for c in cash)
    assert page_heading(filing[10]).startswith("ACME CORP | Consolidated Statements of Cash Flows")


def test_statement_pages_are_recognised_and_discussion_pages_are_not(filing):
    assert [statement_type(p) for p in filing[8:11]] == ["income", "balance_sheet", "cash_flow"]
    assert statement_type(filing[0]) is None and statement_type(filing[12]) is None


def test_questions_are_mapped_to_the_statements_they_need():
    assert wanted_statements(CAPEX_Q) == {"cash_flow"}
    assert wanted_statements("What is the working capital ratio?") == {"balance_sheet"}
    assert wanted_statements("Who is the chief executive?") == set()
    assert "purchases of property plant and equipment" in expand(CAPEX_Q)
    assert expand("Who audits the company?") == "Who audits the company?"


def test_tokenizer_keeps_figures_and_drops_question_boilerplate():
    assert tokenize("What is the FY2018 capex of $1,577 million?") == ["fy", "2018", "capex", "1,577", "million"]


def test_default_search_puts_the_cash_flow_statement_first(filing):
    got = retrieve(build_index("acme", filing), CAPEX_Q)
    assert got.pages[0] == 10
    assert "[p. 11]" in got.as_prompt()          # citations are 1-based, as a PDF viewer counts


def test_statement_ranking_is_what_lifts_the_statement_over_the_discussion(filing):
    index = build_index("acme", filing)
    plain = index.search(CAPEX_Q, k=5, mode="bm25", use_expansion=False, statement_boost=0.0)
    tuned = index.search(CAPEX_Q, k=5, mode="bm25", use_expansion=True, statement_boost=1.0)
    rank = lambda hits: next((h.rank for h in hits if h.chunk.page == 10), 99)
    assert rank(tuned) == 1 and rank(tuned) <= rank(plain)


def test_dense_and_hybrid_modes_run_on_the_faiss_index(filing):
    index = FilingIndex(chunk_pages("acme", filing), get_embedder())
    assert len(index.search(CAPEX_Q, k=5, mode="dense")) == 5
    hybrid = index.search(CAPEX_Q, k=5, mode="hybrid", statement_boost=1.0, bm25_weight=8.0)
    assert len({(h.chunk.page, h.chunk.text) for h in hybrid}) == 5


def test_empty_filing_returns_nothing():
    assert FilingIndex([]).search("anything") == []


def test_the_indian_statement_of_profit_and_loss_is_recognised():
    from sfa.index import statement_type, wanted_statements

    page = "Consolidated Statement of Profit and Loss for the year ended 31 March 2026 " + "12,34,567 " * 50
    assert statement_type(page) == "income"
    assert wanted_statements("What were finance costs?") == {"income"}
    assert wanted_statements("What are trade payables?") == {"balance_sheet"}
