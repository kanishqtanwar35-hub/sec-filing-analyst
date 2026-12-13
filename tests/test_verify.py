import pytest

from sfa.verify import numbers, verify

CTX = "Operating income 1,494 903\nNet sales 5,854 4,796\nPurchases of property (1,577)\nDividends paid (302,578) thousands\nMargin 25.5%"


def test_years_form_numbers_and_small_counts_are_not_figures():
    assert [n.raw for n in numbers("In FY2018 the 10-K (Item 7) lists 3 segments and capex of $1,577 million.", False)] == ["$1,577 million"]
    assert numbers("2018")[:] == [] and numbers("2,018")[0].value == 2018


def test_brackets_and_units_are_read():
    n = numbers("(1,577)")[0]
    assert n.value == 1577 and numbers("65.4%")[0].percent and numbers("$1.6 billion")[0].scale == 1e9


@pytest.mark.parametrize("answer", [
    "Capex was $1,577 million [p. 11].",
    "Capex was $1.58 billion [p. 11].",                      # same figure, other units
    "Dividends paid were $303 million [p. 11].",             # 302,578 thousand, converted and rounded
    "Dividends paid were $303.00 million [p. 11].",
    "Operating margin was 25.5% [p. 9].",
])
def test_printed_figures_are_accepted(answer):
    assert verify(answer, CTX).grounded


@pytest.mark.parametrize("answer", [
    "Capex was $1,757 million [p. 11].",                     # transposed digits
    "Capex was $1,578 million [p. 11].",                     # near miss
    "Operating income rose 65.4% [p. 9].",                   # true, but no working shown
    "Operating margin was 26.5% [p. 9].",
])
def test_unprinted_figures_are_flagged(answer):
    v = verify(answer, CTX)
    assert not v.grounded and v.unsupported


def test_a_calculation_is_accepted_only_with_printed_inputs_and_correct_arithmetic():
    good = "Operating income rose 65.4% [p. 9].\nCALC: (1,494 - 903) / 903 * 100 = 65.4"
    v = verify(good, CTX)
    assert v.grounded and v.calculated == ["65.4%"]
    wrong_maths = "It rose 75.4%.\nCALC: (1,494 - 903) / 903 * 100 = 75.4"
    invented_input = "Margin was 25.6%.\nCALC: 1,499 / 5,854 * 100 = 25.6"
    assert "arithmetic gives" in verify(wrong_maths, CTX).summary()
    assert "inputs not in the filing: 1,499" in verify(invented_input, CTX).summary()


def test_calc_lines_cannot_run_code():
    v = verify("CALC: __import__('os').system('ls') = 1", CTX)
    assert not v.grounded and "cannot be evaluated" in v.summary()


INDIAN_CTX = "Revenue from operations 12,34,56,789.00\nTrade payables 45,67,890\nFinance costs 1,234.56"


@pytest.mark.parametrize("answer", [
    "Revenue from operations was ₹12,34,56,789.00 [p. 1].",
    "Revenue from operations was Rs. 12,34,56,789 [p. 1].",
    "Revenue from operations was ₹12.35 crore [p. 1].",
    "Trade payables were Rs.45.68 lakh [p. 1].",
    "Finance costs were INR 1,234.56 Crores [p. 1].",
])
def test_indian_figures_are_accepted_when_printed(answer):
    v = verify(answer, INDIAN_CTX)
    assert v.grounded and len(v.found) == 1


@pytest.mark.parametrize("answer", [
    "Revenue from operations was ₹12,43,56,789.00 [p. 1].",
    "Revenue from operations was Rs. 99,34,56,789 [p. 1].",
    "Revenue from operations was ₹12.53 crore [p. 1].",
    "Trade payables were Rs.46.78 lakh [p. 1].",
])
def test_fabricated_indian_figures_are_flagged_not_skipped(answer):
    v = verify(answer, INDIAN_CTX)
    assert not v.grounded and v.unsupported


def test_page_citations_are_not_mistaken_for_figures():
    assert verify("See the cash flow statement [p. 60] and [p. 61, 62].", CTX).summary() == "No figures to check."
