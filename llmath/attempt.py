"""Check a student's own solution line by line and find its first error, without a model.

Two things are recomputed: written arithmetic ("12 × 3,5 = 43", llmath.stepcheck) and equations in one
unknown, where a line must keep the solutions of the line before it ("2x + 5 = 15", then "2x = 20").
A line that is neither stays unmarked: "not checked", not "correct".
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from sympy import Poly, PolynomialError, Rational, Symbol, real_roots, sympify

from .cascade import answers_agree
from .extract import extract_answer
from .normalize import number_convention
from .stepcheck import check_text

MAX_LINES = 60
_ARROW = re.compile(r"\s*(?:⇒|⟹|=>|→|\\Rightarrow|\bise\b)\s*")
_BETWEEN = re.compile(r"\s*(?:\bveya\b|\bya da\b|\bve\b|\bor\b|;|,(?=\s*[a-zA-Z][₀-₉_\d]*\s*=))\s*")
_SIDE = re.compile(r"[\d.,+\-*/^()\sa-zA-Z]+")
_TERM = re.compile(r"\d+(?:[.,]\d+)?|[a-zA-Z]|[+\-*/^()]")


@dataclass
class Line:
    number: int
    text: str
    kind: str | None = None            # "hesap", "denklem" or None: nothing here could be recomputed
    ok: bool = True
    notes: list[str] = field(default_factory=list)


def _side(text: str, letter: str) -> Poly | None:
    """A polynomial with small powers and constant divisors, built term by term; None for anything else."""
    if not _SIDE.fullmatch(text) or not text.strip():
        return None
    tokens = _TERM.findall(text)
    if len(tokens) > 60 or "".join(tokens) != re.sub(r"\s", "", text):
        return None
    x, position = Symbol(letter), 0

    def peek():
        return tokens[position] if position < len(tokens) else None

    def take():
        nonlocal position
        position += 1
        return tokens[position - 1]

    def total():
        value = product()
        while peek() in ("+", "-"):
            value = value + product() if take() == "+" else value - product()
        return value

    def product():
        value = signed()
        while peek() is not None and peek() not in ("+", "-", ")"):
            if peek() == "/":
                take()
                divisor = signed()
                if divisor.degree() > 0 or divisor.is_zero:
                    raise ValueError("bölen")
                value = value * Poly(1 / divisor.LC(), x)
                continue
            if peek() == "*":
                take()
            value = value * signed()                      # 2x, 3(x + 1)
        return value

    def signed():
        if peek() in ("-", "+"):
            return -signed() if take() == "-" else signed()
        token = take() if peek() else ""
        if token == "(":
            value = total()
            if peek() != ")":
                raise ValueError("parantez")
            take()
        elif token[:1].isdigit():
            value = Poly(Rational(token.replace(",", ".")), x)
        elif token == letter:
            value = Poly(x, x)
        else:
            raise ValueError(token)
        if peek() == "^":
            take()
            power = take() if peek() else ""
            if not power.isdigit() or int(power) > 4:
                raise ValueError("üs")
            value = value ** int(power)
        return value

    try:
        value = total()
    except (ValueError, PolynomialError, IndexError):
        return None
    return value if position == len(tokens) and value.degree() <= 6 else None


def _clean(text: str) -> str:
    text = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", text)
    text = re.sub(r"\\(?:times|cdot)|[×·∙⋅]", "*", text).replace("÷", "/").replace("−", "-").replace("–", "-")
    text = text.replace("²", "^2").replace("³", "^3")
    text = re.sub(r"\b([a-zA-Z])(?:_?\{?\d\}?|[₀-₉])(?=\s*=)", r"\1", text)      # x1, x_2, x₂ name the same unknown
    return re.sub(r"\\[()\[\]]|\$", " ", text).strip().rstrip(".")


def solutions(text: str) -> tuple[str, frozenset, bool] | None:
    """(unknown, real solutions, written as "x = value") of an equation line; None when it is not one."""
    found, letters, direct = set(), set(), True
    for part in _BETWEEN.split(_clean(text)):
        part = part.split(":")[-1]                        # "Denklem: 2x + 5 = 15"
        sides = [s.strip() for s in part.split("=")]
        names = set(re.findall(r"[a-zA-Z]", part))
        if len(sides) < 2 or len(names) != 1:
            return None
        letters |= names
        letter = next(iter(names))
        first, last = _side(sides[0], letter), _side(sides[-1], letter)     # x = 10/2 = 5
        if first is None or last is None or first == last:
            return None
        difference = first - last
        if difference.degree() < 1:
            return None
        found |= set(real_roots(difference))
        direct &= sides[0] == letter and last.degree() < 1
    return (letters.pop(), frozenset(found), direct) if len(letters) == 1 else None


def _shown(letter: str, values: frozenset) -> str:
    def value(v) -> str:
        v = sympify(v)
        if v.is_Rational and v.q != 1:
            decimal = v.p / v.q
            return f"{decimal:g}".replace(".", ",") if round(decimal, 3) == decimal else f"{v.p}/{v.q}"
        return str(v) if v.is_Rational else f"{float(v):.3f}".rstrip("0").replace(".", ",")
    return " ya da ".join(f"{letter} = {value(v)}" for v in sorted(values, key=float)) or "gerçek çözüm yok"


def check_attempt(solution: str, lang: str = "tr") -> dict:
    """Every line with its marks, the number of the first wrong line and the student's final answer."""
    convention = number_convention(solution) or lang
    lines, before = [], None
    texts = [t.strip() for t in solution.splitlines() if t.strip()][:MAX_LINES]
    for number, text in enumerate(texts, start=1):
        line = Line(number, text)
        for check in check_text(text, number, convention):
            line.kind = "hesap"
            if not check.ok:
                line.ok = False
                line.notes.append(f"{check.text} tutmuyor, doğrusu {check.expected}")
        for part in _ARROW.split(text):
            now = solutions(part)
            if now is None:
                continue
            letter, values, direct = now
            if before and before[0] == letter:
                line.kind = line.kind or "denklem"
                one_root = direct and values and values < before[1]
                if values != before[1] and not one_root:
                    line.ok = False
                    line.notes.append(f"Önceki satırdan {_shown(letter, before[1])} çıkar, "
                                      f"bu satırdan {_shown(letter, values)}")
                if one_root:                              # the other root may follow on its own line
                    continue
            before = (letter, values)
        lines.append(line)
    first = next((line.number for line in lines if not line.ok), None)
    return {"lines": [asdict(line) for line in lines], "first": first, "answer": extract_answer(solution).answer,
            "checked": sum(line.kind is not None for line in lines)}


def same_answer(a: str | None, b: str | None) -> bool:
    return bool(a and b) and answers_agree(a, b)
