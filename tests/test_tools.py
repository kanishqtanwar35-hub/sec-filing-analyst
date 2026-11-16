import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_secrets import scan  # noqa: E402


def test_generation_eval_scores_right_wrong_and_refused_answers(filing, no_spend):
    import generation_eval as ge

    assert ge.numeric_match("Capex was $1,577 million", "$1577.00") is True
    assert ge.numeric_match("Capex was $1,757 million", "$1577.00") is False
    assert ge.numeric_match("anything", "Yes, margins improved.") is None
    qs = [dict(financebench_id="a", doc_name="acme", question="What is capital expenditure in the cash flow statement?", answer="$1577.00")]

    def right(url, payload, key):
        yield "Capex was $1,577 million [p. 11]."

    def wrong(url, payload, key):
        yield "Capex was $1,757 million [p. 11]."
    good, bad = ge.run(qs, {"acme": filing}, transport=right), ge.run(qs, {"acme": filing}, transport=wrong)
    assert good["numeric_match"] == 1.0 and good["passed_checks"] == 1.0
    assert bad["numeric_match"] == 0.0 and bad["passed_checks"] == 0.0 and bad["flagged_and_wrong"] == 1.0


def test_app_works_in_retrieval_mode_and_with_a_model(filing, no_spend, monkeypatch):
    pytest.importorskip("gradio")
    import app
    from sfa import llm
    from sfa.answer import build_index

    monkeypatch.setattr(app, "load", lambda path: build_index("acme", filing))
    q = "What is capital expenditure in the cash flow statement?"
    last = list(app.respond("acme.pdf", q))[-1]
    assert "Most relevant pages: 11" in last[0] and "Retrieval mode" in last[1] and "Page 11" in last[2]

    monkeypatch.setenv("SFA_LLM_ENABLED", "1")

    def fake(system, user, budget=None, **kw):
        yield "Capex was $1,577 million "
        yield "[p. 11]."
    monkeypatch.setattr(llm, "stream_chat", fake)
    steps = list(app.respond("acme.pdf", q))
    assert steps[0][1] == "Writing..." and steps[-1][1].startswith("Checked.")
    assert list(app.respond(None, ""))[-1][1].startswith("Upload")
    assert app.build() is not None


def test_secret_scanner_blocks_keys_and_this_repository_is_clean(tmp_path):
    leak = tmp_path / "settings.py"
    leak.write_text('API_KEY = "sk-' + "a" * 30 + '"\n')
    assert scan([str(leak)])
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    files = [str(ROOT / f) for f in listed] or [str(p) for p in ROOT.rglob("*.py") if ".venv" not in p.parts]
    assert scan(files) == []
