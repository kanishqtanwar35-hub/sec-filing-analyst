import logging
import sys
from pathlib import Path

import pytest

logging.getLogger("faiss.loader").setLevel(logging.WARNING)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "app"))

FILLER = ("The company operates in several segments and markets its products worldwide. Management reviews "
          "performance regularly and discusses risks, competition, regulation and strategy at length. ") * 6


def _numbers(seed: int) -> str:
    return "\n".join(f"Other line item {i}   {1000 + seed * 37 + i * 13:,}   {900 + seed * 29 + i * 11:,}" for i in range(45))


@pytest.fixture(scope="session")
def filing() -> list[str]:
    """A small invented filing: discussion pages plus the three primary statements."""
    pages = [f"Item {i}. Business overview\n{FILLER}\nCapital expenditures and cash flows are discussed in general terms here."
             for i in range(8)]
    pages.append("ACME CORP\nConsolidated Statements of Operations\n(In millions)\n"
                 "Net sales   5,854   4,796\nCost of sales   3,100   2,650\nOperating income   1,494   903\n" + _numbers(1))
    pages.append("ACME CORP\nConsolidated Balance Sheets\n(In millions)\n"
                 "Total current assets   9,210   8,400\nTotal current liabilities   4,105   3,980\nTotal assets   21,340   19,870\n" + _numbers(2))
    pages.append("ACME CORP\nConsolidated Statements of Cash Flows\n(In millions)\n"
                 "Net cash provided by operating activities   2,410   2,105\n"
                 "Purchases of property, plant and equipment   (1,577)   (1,373)\nDividends paid   (302,578)\n" + _numbers(3))
    pages += [f"Notes to financial statements {i}\n{FILLER}" for i in range(4)]
    return pages


@pytest.fixture()
def no_spend(tmp_path, monkeypatch):
    monkeypatch.setenv("SFA_LEDGER", str(tmp_path / "spend.json"))
    for k in ("SFA_LLM_ENABLED", "SFA_LLM_BASE_URL", "SFA_LLM_API_KEY", "SFA_LLM_USD_PER_MTOK_IN", "SFA_LLM_USD_PER_MTOK_OUT"):
        monkeypatch.delenv(k, raising=False)
    return tmp_path
