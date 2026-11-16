import pytest

from sfa import llm
from sfa.answer import NOT_FOUND, Answer, answer_stream, build_index

Q = "What is the FY2018 capital expenditure amount? Use the cash flow statement."


def model_says(text, seen=None):
    def transport(url, payload, key):
        if seen is not None:
            seen.append((url, payload, key))
        for word in text.split(" "):
            yield word + " "
    return transport


def test_generation_is_off_by_default(no_spend):
    assert not llm.enabled()


def test_answer_streams_piece_by_piece_then_reports_checks(filing, no_spend):
    seen = []
    out = list(answer_stream(build_index("acme", filing), Q, transport=model_says("Capex was $1,577 million [p. 11].", seen)))
    assert len(out) > 4 and all(isinstance(p, str) for p in out[:-1])      # streamed, not one block
    final = out[-1]
    assert isinstance(final, Answer) and final.trusted and final.cited_pages == [11]
    system = seen[0][1]["messages"][0]["content"]
    assert "CALC:" in system and NOT_FOUND in system and seen[0][1]["stream"] is True and seen[0][1]["temperature"] == 0


def test_invented_figure_and_invented_citation_are_both_caught(filing, no_spend):
    final = list(answer_stream(build_index("acme", filing), Q, transport=model_says("Capex was $1,757 million [p. 99].")))[-1]
    assert not final.trusted and final.bad_citations == [99] and "1,757" in final.verdict.summary()


def test_uncited_answer_is_not_trusted_but_an_honest_refusal_is(filing, no_spend):
    index = build_index("acme", filing)
    assert not list(answer_stream(index, Q, transport=model_says("Capex was $1,577 million.")))[-1].trusted
    assert list(answer_stream(index, Q, transport=model_says(NOT_FOUND)))[-1].trusted


def test_call_cap_stops_before_sending(no_spend):
    budget, seen = llm.Budget(max_calls=1), []
    list(llm.stream_chat("s", "u", budget, transport=model_says("ok", seen)))
    with pytest.raises(llm.BudgetExceeded):
        list(llm.stream_chat("s", "u", budget, transport=model_says("ok", seen)))
    assert len(seen) == 1


def test_hosted_endpoint_needs_prices_and_respects_the_monthly_cap(no_spend, monkeypatch):
    monkeypatch.setenv("SFA_LLM_BASE_URL", "https://api.example.com/v1")
    seen = []
    with pytest.raises(llm.BudgetExceeded):
        list(llm.stream_chat("s", "u", llm.Budget(), transport=model_says("ok", seen)))
    with pytest.raises(llm.BudgetExceeded):
        list(llm.stream_chat("s", "u", llm.Budget(monthly_usd=0.0001, usd_in=1000, usd_out=1000), transport=model_says("ok", seen)))
    assert seen == []
    assert llm.is_local("http://localhost:11434/v1") and not llm.is_local("https://localhost.evil.com/v1")


def test_spend_is_recorded_even_if_the_reader_stops_early(no_spend):
    budget = llm.Budget(usd_in=3.0, usd_out=3.0)
    stream = llm.stream_chat("s" * 3000, "u", budget, transport=model_says("a b c d"))
    next(stream)
    stream.close()
    assert budget.calls == 1 and llm.Budget().spent() > 0


def test_key_is_scrubbed_from_errors(monkeypatch):
    def boom(req, timeout):
        raise OSError("401 unauthorised for sk-test-abcdef123456")
    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    with pytest.raises(RuntimeError) as err:
        list(llm._sse("https://api.example.com/v1/chat/completions", {}, "sk-test-abcdef123456"))
    assert "sk-test-abcdef123456" not in str(err.value)
