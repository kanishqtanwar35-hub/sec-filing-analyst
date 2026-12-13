import os
import shutil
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
    listed = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, encoding="utf-8").stdout.split("\0")
    files = [str(ROOT / f) for f in listed if f] or [str(p) for p in ROOT.rglob("*.py") if ".venv" not in p.parts]
    assert scan(files) == []


KEY_LINE = ('API_KEY = "sk-' + "a" * 30 + '"\n').encode()


def _throwaway_repo(folder):
    """A new git repository that contains only this project's scripts."""
    shutil.copytree(ROOT / "scripts", folder / "scripts", ignore=shutil.ignore_patterns("__pycache__"))

    def git(*args, **options):
        who = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
        return subprocess.run(["git", *who, *args], cwd=folder, capture_output=True, text=True, **options)
    git("init", "-q", check=True)
    git("add", ".", check=True)
    git("commit", "-qm", "base", check=True)
    return git


def _staged_check(folder):
    return subprocess.run([sys.executable, "scripts/check_secrets.py", "--staged"], cwd=folder, capture_output=True, text=True)


@pytest.mark.parametrize("name, committed, left_in_folder", [
    ("my notes.py", KEY_LINE, None),                                  # a space in the name
    ("\u0928\u094b\u091f.py", KEY_LINE, None),                            # a name in Hindi
    ("conf.py", KEY_LINE, b"API_KEY = ''\n"),                         # removed from the folder, not from the commit
    ("notes.txt", KEY_LINE.decode().encode("utf-16"), None),          # how Windows PowerShell can save text
    ("gemini.txt", b"AQ." + b"a" * 40, None),                         # Google's newer key format
])
def test_staged_check_reads_what_is_being_committed(tmp_path, name, committed, left_in_folder):
    git = _throwaway_repo(tmp_path)
    assert _staged_check(tmp_path).returncode == 0
    (tmp_path / name).write_bytes(committed)
    git("add", name, check=True)
    if left_in_folder is not None:
        (tmp_path / name).write_bytes(left_in_folder)
    run = _staged_check(tmp_path)
    assert run.returncode == 1 and "BLOCKED" in run.stdout


def test_staged_check_covers_a_key_added_while_renaming(tmp_path):
    git = _throwaway_repo(tmp_path)
    (tmp_path / "old.py").write_bytes(b"x = 1\n" * 20)
    git("add", "old.py", check=True)
    git("commit", "-qm", "add", check=True)
    git("mv", "old.py", "new.py", check=True)
    (tmp_path / "new.py").write_bytes(b"x = 1\n" * 20 + KEY_LINE)
    git("add", "new.py", check=True)
    assert "new.py:21" in _staged_check(tmp_path).stdout


@pytest.mark.skipif(not shutil.which("sh"), reason="needs sh, which comes with Git Bash on Windows")
def test_hook_skips_a_python3_that_does_not_run(tmp_path):
    git = _throwaway_repo(tmp_path)
    programs = tmp_path / ".git" / "programs"
    programs.mkdir()
    (programs / "python3").write_bytes(b"#!/bin/sh\nexit 49\n")        # what the Microsoft Store shortcut does
    (programs / "python").write_bytes(f'#!/bin/sh\nexec "{Path(sys.executable).as_posix()}" "$@"\n'.encode())
    for program in programs.iterdir():
        program.chmod(0o755)
    env = {**os.environ, "PATH": str(programs) + os.pathsep + os.environ["PATH"]}
    subprocess.run(["sh", "scripts/install_hooks.sh"], cwd=tmp_path, capture_output=True, check=True)

    (tmp_path / "ok.py").write_bytes(b"x = 1\n")
    git("add", "ok.py", check=True)
    assert git("commit", "-qm", "harmless", env=env).returncode == 0
    (tmp_path / "leak.py").write_bytes(KEY_LINE)
    git("add", "leak.py", check=True)
    stopped = git("commit", "-qm", "leak", env=env)
    assert stopped.returncode != 0 and "leak.py" in stopped.stdout + stopped.stderr
