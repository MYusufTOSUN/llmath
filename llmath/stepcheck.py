"""Recompute the arithmetic a solution writes down, without a model.

Every numeric equality in a step ("12 × 3,5 = 42") is computed again with exact fractions. The check only
speaks about what it can compute: equalities with a variable, a function or an unknown word are skipped,
so a step without a mark is "not checked", not "correct".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .normalize import number_convention, number_readings
from .taxonomy import solution_steps

UNITS = ("TL|lira|liradır|kuruş|dolar|dollars?|cents?|sent|euro|avro|USD|km|cm|mm|dm|m|metre|meters?|kilometre|miles?|mil|"
         "kg|gr|gram|g|ton|lt|litre|liters?|litres?|L|ml|saat|hours?|dakika|minutes?|dk|saniye|seconds?|sn|gün|days?|"
         "hafta|weeks?|ay|months?|yıl|years?|yaş|adet|tane|kişi|inches|inch|feet|ft|pounds?|ounces?")
_UNIT = re.compile(rf"(?<=[\d)%\s])(?:{UNITS})(?:\s*/\s*(?:{UNITS}))?(?:\^?[23]|[²³])?(?![\w'’])")
_FRACTION = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
_ARITHMETIC = r"[\d\s.,+\-*/()^%]"
_RELATION = re.compile(r"(?<![<>!=])(=|≈|\\approx)(?!=)")
_NUMBER = re.compile(r"\d[\d.,]*\d|\d")
_OPERATION = re.compile(r"\d\s*[)%]*\s*[+\-*/^]")
# A word before the expression that makes it something other than plain arithmetic
_FUNCTIONS = {"log", "ln", "sin", "cos", "tan", "cot", "mod", "sqrt", "yüzde", "percent", "exp", "ebob", "ekok",
              "gcd", "lcm", "max", "min", "karekök", "karesi", "küpü"}


@dataclass(frozen=True)
class Check:
    step: int            # 1-based, numbered like the labelling page
    text: str            # the equality as it was read
    ok: bool
    expected: str        # the recomputed left side


def _clean(text: str) -> str:
    for _ in range(3):                              # nested fractions
        text = _FRACTION.sub(r"((\1)/(\2))", text)
    text = re.sub(r"\\(?:text|mathrm|textbf|mbox|mathbf|boxed)\s*\{([^{}]*)\}", r" \1 ", text)
    text = re.sub(r"\\(?:times|cdot)|×|·|∙|⋅", "*", text)
    text = re.sub(r"\\div|÷", "/", text)
    text = re.sub(r"\\(?:left|right|displaystyle|quad|qquad|,|;|:|!| )", " ", text)
    text = text.replace("{,}", ",").replace("−", "-").replace("–", "-").replace("\\%", "%")
    text = re.sub(r"\^\{(\d+)\}", r"^\1", text)
    text = re.sub(r"\\?\$|₺|€|£|\*\*|`|\\\(|\\\)|\\\[|\\\]", " ", text)
    text = re.sub(r"(?<=\d)\s+[xX]\s+(?=\d)", " * ", text)
    return _UNIT.sub(" ", text)


class _Unreadable(ValueError):
    pass


def _evaluate(expression: str, number) -> Fraction:
    """Exact value of an arithmetic expression; `number` turns a number token into a Fraction."""
    tokens = re.findall(r"\d[\d.,]*\d|\d|[+\-*/()^%]", expression)
    if "".join(tokens) != re.sub(r"\s", "", expression):
        raise _Unreadable(expression)
    position = 0

    def peek() -> str | None:
        return tokens[position] if position < len(tokens) else None

    def take() -> str:
        nonlocal position
        position += 1
        return tokens[position - 1]

    def total() -> Fraction:
        value = product()
        while peek() in ("+", "-"):
            value = value + product() if take() == "+" else value - product()
        return value

    def product() -> Fraction:
        value = signed()
        while peek() in ("*", "/"):
            if take() == "*":
                value *= signed()
            else:
                divisor = signed()
                if divisor == 0:
                    raise _Unreadable("sıfıra bölme")
                value /= divisor
        return value

    def signed() -> Fraction:
        if peek() == "-":
            take()
            return -signed()
        base = atom()
        if peek() == "^":
            take()
            exponent = signed()
            if exponent.denominator != 1 or abs(exponent) > 60 or (base == 0 and exponent < 0):
                raise _Unreadable("üs")
            base = base ** int(exponent)
        while peek() == "%":
            take()
            base /= 100
        return base

    def atom() -> Fraction:
        token = peek()
        if token == "(":
            take()
            value = total()
            if peek() != ")":
                raise _Unreadable("parantez")
            take()
            return value
        if token is None or not token[0].isdigit():
            raise _Unreadable(expression)
        return number(take())

    value = total()
    if position != len(tokens):                    # "3 5" or "3 1/2": two numbers without an operator
        raise _Unreadable(expression)
    return value


def _left(segment: str) -> str | None:
    """The arithmetic at the end of the text before "=", or None when it belongs to something else."""
    match = re.search(rf"{_ARITHMETIC}*$", segment)
    text = match.group(0)
    stripped = text.lstrip(" \t.,%")
    before = segment[: len(segment) - len(stripped)]
    if not stripped or stripped[0] in "+*/^)-":
        return None
    if before and not before[-1].isspace() and before[-1] not in ":;,.>→*(":
        return None                                 # f(3), x2, √16
    word = re.search(r"([^\W\d_]+)[\s:]*$", before)
    if word and word.group(1).lower() in _FUNCTIONS:
        return None
    if before.rstrip() and before.rstrip()[-1] in "√\\^_|{}":
        return None
    return stripped.strip()


def _right(segment: str) -> str | None:
    match = re.match(rf"{_ARITHMETIC}*", segment)
    text = match.group(0)
    after = segment[len(text):]
    if after and not text.endswith((" ", "\t")) and (after[0].isalnum() or after[0] in "\\√_{"):
        return None                                 # 15x
    if re.match(r"[a-zA-Z](?![\w'’])|\\|√", after):   # 15 x, 3 \pi
        return None
    text = text.strip().rstrip(".,").strip()
    return text if text and text[-1] not in "+-*/^(" else None


def _shown(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text.replace(".", ",")


def _matches(left: Fraction, right: Fraction, left_text: str, right_text: str, relation: str) -> bool:
    if left == right:
        return True
    if "%" in left_text + right_text and (left == right * 100 or left * 100 == right):
        return True                                 # (15/30) × 100 = 50%
    decimals = re.search(r"\d[.,](\d+)$", right_text)
    places = len(decimals.group(1)) if decimals else 0
    difference = abs(left - right)
    if relation != "=":
        return difference <= max(Fraction(1, 10 ** places), abs(left) / 50)
    if left.denominator != 1 and right.denominator == 1 and places == 0:
        return difference < 1                       # 24 / 7 = 3: a quotient, or rounded to a whole number
    return places > 0 and difference <= Fraction(1, 10 ** places)      # rounded or cut decimal


def check_text(text: str, step: int, convention: str) -> list[Check]:
    checks = []
    for line in _clean(text).splitlines():
        parts = _RELATION.split(line)
        for i in range(1, len(parts), 2):
            left, right = _left(parts[i - 1]), _right(parts[i + 1])
            if left is None or right is None or not _OPERATION.search(left):
                continue                            # "%30'u 800 = 0,30 × 800": a bare number names something else
            verdicts = []
            for order in ((convention, "en" if convention == "tr" else "tr")):
                def number(token: str, reading=order) -> Fraction:
                    readings, ambiguous = number_readings(token)
                    return Fraction(readings[1 if ambiguous and reading == "en" else 0])
                try:
                    a, b = _evaluate(left, number), _evaluate(right, number)
                except (ValueError, ZeroDivisionError):
                    continue
                relation = "=" if parts[i] == "=" else "≈"
                ok = _matches(a, b, left, right, relation)
                if not ok and _OPERATION.search(right):
                    # a running total: "15 + 10 = 25 + 5 = 30" carries the sum on to the next term
                    ok = number(_NUMBER.search(right).group(0)) == a
                verdicts.append((ok, a, relation))
            if not verdicts:
                continue
            # an equality that holds in either reading of an ambiguous number is not an error
            ok, value, relation = next((v for v in verdicts if v[0]), verdicts[0])
            checks.append(Check(step, f"{left} {relation} {right}".replace("*", "×"), ok, _shown(value)))
    return checks


def check_solution(solution: str, lang: str = "tr") -> list[Check]:
    """All recomputed equalities of a step-by-step solution, in order."""
    convention = number_convention(solution) or lang
    return [check for i, step in enumerate(solution_steps(solution), start=1)
            for check in check_text(step, i, convention)]
