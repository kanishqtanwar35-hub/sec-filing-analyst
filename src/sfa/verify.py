"""Check every figure in an answer against the text it claims to come from.

A language model can produce a fluent sentence with a number that appears nowhere in the
filing. A prompt can discourage that; it cannot rule it out. This module rules on each
number after the fact, with no model involved:

  found        the figure is printed in the retrieved pages (allowing for units and rounding)
  calculated   the answer shows its working on a CALC line, every input is printed in the
               retrieved pages, and the arithmetic is right
  unsupported  neither. The answer is flagged and the figure is named.

An earlier design also accepted any figure that equalled some ratio, change, difference or sum
of two printed numbers. Measured on FinanceBench it accepted about three quarters of
fabricated figures, because a page with a hundred numbers offers thousands of pairs. It is
kept as `is_derivable` for the evaluation only and plays no part in a verdict.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

_NUM = re.compile(
    r"(?<![\w.,])(?P<open>\()?(?P<sign>-)?(?P<cur>(?:[$€£₹]|Rs\.?|INR)\s?)?(?P<int>\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?P<frac>\.\d+)?(?P<close>\))?"
    r"(?:\s?(?P<unit>%|percent(?:age points)?|bps|basis points|trillion|billion|million|thousand|bn|mn|[Cc]rores?|[Cc]r\.?|[Ll]akhs?|[Ll]acs?|[xX](?![a-zA-Z])))?"
    r"(?![\d,]*\d|\.\d|-?[A-Za-z])")
SCALE = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9, "trillion": 1e12,
         "crore": 1e7, "crores": 1e7, "cr": 1e7, "cr.": 1e7, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5}
SHIFTS = [10.0 ** e for e in (-9, -6, -3, 0, 3, 6, 9)]
# A figure written in lakh or crore may come from a table in rupees, thousands, lakhs, millions or crores.
# These shifts are tried only for such figures, so they do not loosen the check on any other figure.
INDIAN_SHIFTS = {scale: [unit / scale for unit in (1.0, 1e3, 1e5, 1e6, 1e7)] for scale in (1e5, 1e7)}


@dataclass(frozen=True)
class Num:
    value: float       # as written, sign dropped: statements print outflows in brackets, prose does not
    decimals: int
    percent: bool
    scale: float       # 1e6 for "million" and so on; 1.0 when no unit word follows
    marked: bool       # carries a currency sign, unit word, percent sign or decimals
    raw: str


def numbers(text: str, keep_plain_small: bool = True) -> list[Num]:
    """All figures in a text. Years and form numbers ("FY2018", "10-K") are not figures."""
    out = []
    for m in _NUM.finditer(text):
        whole, frac, unit = m["int"], m["frac"] or "", (m["unit"] or "").lower()
        value = float(whole.replace(",", "") + frac)
        percent = unit in ("%", "percent", "percentage points")
        marked = bool(m["cur"] or unit or frac or "," in whole)
        if not marked and "," not in whole and len(whole) == 4 and 1900 <= value <= 2100:
            continue  # a year
        if not marked and value < 13 and not keep_plain_small:
            continue  # "3 segments", "Item 7": not a financial claim worth checking
        out.append(Num(value, len(frac) - 1 if frac else 0, percent, SCALE.get(unit, 1.0), marked, m.group().strip()))
    return out


def _rounds_to(candidates: np.ndarray, target: float, decimals: int) -> np.ndarray:
    return np.abs(candidates - target) <= 0.5 * 10.0 ** (-decimals) + 1e-9


def _sig_digits(n: Num) -> int:
    return len(re.sub(r"\D", "", f"{n.value:.{n.decimals}f}").lstrip("0")) or 1


def is_found(n: Num, context: np.ndarray) -> bool:
    """Printed in the context, either as written or in other units: 302,578 in a table headed
    "thousands" supports "$303 million" and "$0.30 billion". Across units the figure has been
    rounded by whoever converted it, so trailing zeros are not treated as precision."""
    if context.size == 0:
        return False
    if _rounds_to(context, n.value, n.decimals).any():
        return True
    if n.percent or _sig_digits(n) < 2:
        return False  # too little precision to justify trying other units
    shown = f"{n.value:.{n.decimals}f}"
    loose = len(shown.rstrip("0").split(".")[1]) if "." in shown else 0
    return any(_rounds_to(context * s, n.value, loose).any() for s in INDIAN_SHIFTS.get(n.scale, SHIFTS) if s != 1.0)


def is_derivable(n: Num, context: np.ndarray, max_operands: int = 400) -> bool:
    """Equals a ratio, percentage change, difference or sum of two printed figures."""
    c = np.unique(context[context > 0])
    if c.size < 2:
        return False
    if c.size > max_operands:
        c = c[-max_operands:]
    a, b = np.meshgrid(c, c, indexing="ij")
    target, d = n.value, n.decimals
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = a / b
        if n.percent:
            tests = [ratio * 100, (ratio - 1) * 100]
        else:
            tests = [ratio, ratio * 100, (ratio - 1) * 100, a - b, a + b, ratio * 365, (a + b) / 2]
        return any(_rounds_to(np.abs(t), target, d).any() for t in tests)


CITATION = re.compile(r"\[p\.?\s*\d+(?:\s*[,\-]\s*\d+)*\]", re.I)
_CALC = re.compile(r"^\s*CALC:\s*(?P<expr>[^=\n]+?)\s*=\s*(?P<result>[^\n]+?)\s*$", re.M)
_ALLOWED = re.compile(r"^[\d\s.,+\-*/()%$]+$")


def _evaluate(expr: str) -> float | None:
    """Arithmetic only: digits, + - * / and brackets. Anything else is refused."""
    import ast
    import operator as op

    if not _ALLOWED.match(expr):
        return None
    ops = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.USub: op.neg, ast.UAdd: op.pos}

    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.operand))
        raise ValueError("not arithmetic")

    try:
        return walk(ast.parse(re.sub(r"[,$%]", "", expr), mode="eval").body)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def check_calculations(answer: str, context: np.ndarray) -> tuple[list[Num], list[str]]:
    """Results of CALC lines whose inputs are all printed and whose arithmetic holds,
    and a description of every CALC line that fails."""
    good, bad = [], []
    for m in _CALC.finditer(answer):
        expr, result = m["expr"], numbers(m["result"])
        value = _evaluate(expr)
        if value is None or not result:
            bad.append(f"{m.group().strip()} (cannot be evaluated)")
            continue
        r = result[0]
        missing = [n.raw for n in numbers(expr) if n.value not in (100.0, 365.0, 2.0, 1.0) and not is_found(n, context)]
        if missing:
            bad.append(f"{m.group().strip()} (inputs not in the filing: {', '.join(missing)})")
        elif not _rounds_to(np.array([abs(value)]), r.value, r.decimals).any():
            bad.append(f"{m.group().strip()} (arithmetic gives {value:,.4g})")
        else:
            good.append(r)
    return good, bad


@dataclass
class Verdict:
    found: list[str]
    calculated: list[str]
    unsupported: list[str]

    @property
    def grounded(self) -> bool:
        return not self.unsupported

    def summary(self) -> str:
        if not (self.found or self.calculated or self.unsupported):
            return "No figures to check."
        if self.unsupported:
            return "Not verified: " + "; ".join(self.unsupported)
        parts = [f"{len(self.found)} figure(s) found in the cited pages"] if self.found else []
        if self.calculated:
            parts.append(f"{len(self.calculated)} calculation(s) checked")
        return "Verified: " + ", ".join(parts) + "."


def verify(answer: str, context: str) -> Verdict:
    ctx = np.array([n.value for n in numbers(context)], dtype="float64")
    calc_ok, calc_bad = check_calculations(answer, ctx)
    v = Verdict([], [], list(calc_bad))
    prose = CITATION.sub("", _CALC.sub("", answer))
    for n in numbers(prose, keep_plain_small=False):
        if is_found(n, ctx):
            v.found.append(n.raw)
        elif any(_rounds_to(np.array([c.value]), n.value, n.decimals).any() for c in calc_ok):
            v.calculated.append(n.raw)
        else:
            v.unsupported.append(f"{n.raw} is not in the cited pages")
    return v
