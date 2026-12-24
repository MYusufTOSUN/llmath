"""Number guard: rewrite the Turkish numbers of a question before a model sees it.

Models that answer with a program often copy a Turkish decimal into the code with its comma, so that
"8,4" becomes Rational(8, 4) = 2. The program runs without an error and prints a wrong answer. The guard
removes the cause: 8,4 -> 8.4, 12.450 -> 12450, 1.250,75 -> 1250.75. The numbers keep their values; only
the way they are written changes.
"""

from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass

from .normalize import _TEXT_NUMBER, _convention_of, number_convention

# Formulas are left alone: MATH questions write numbers the English way inside $...$
_FORMULA = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\(.*?\\\)|\\\[.*?\\\]", re.DOTALL)
_DECIMAL_COMMA_LATEX = re.compile(r"(\d)\{,\}(\d)")


@dataclass(frozen=True)
class Change:
    before: str
    after: str


def _plain(token: str, thousands: bool) -> str | None:
    """The token in plain notation (dot decimal, no separators), or None when it stays as it is."""
    kind = _convention_of(token)
    if kind == "tr":
        return token.replace(".", "").replace(",", ".")
    if kind is None and re.fullmatch(r"\d{1,3},\d{3}", token):     # 3,125 in a Turkish question is a decimal
        return token.replace(",", ".")
    if kind is None and thousands and re.fullmatch(r"\d{1,3}\.\d{3}", token):
        return token.replace(".", "")
    return None


def protect_numbers(text: str, lang: str = "tr") -> tuple[str, list[Change]]:
    """The question with its Turkish numbers rewritten, and what was changed.

    English questions are returned unchanged. A coordinate such as "(3,5)", a list such as "1,2,3" and a
    date are not numbers with a decimal comma and stay as they are. When the text itself writes decimals
    the English way ("3.5"), "1.250" is not taken for a Turkish 1250.
    """
    if lang != "tr":
        return text, []
    thousands = number_convention(_FORMULA.sub(" ", text)) != "en"
    changes: list[Change] = []

    def rewrite(part: str) -> str:
        def one(match: re.Match) -> str:
            before = part[match.start() - 1] if match.start() else ""
            after = part[match.end()] if match.end() < len(part) else ""
            token = match.group(0)
            inside_pair = before in "([{" and after in ")]}" and before and after
            plain = None if inside_pair else _plain(token, thousands)
            if plain is None:
                return token
            changes.append(Change(token, plain))
            return plain
        return _TEXT_NUMBER.sub(one, part)

    out, last = [], 0
    for formula in _FORMULA.finditer(text):
        out += [rewrite(text[last:formula.start()]), formula.group(0)]
        last = formula.end()
    out.append(rewrite(text[last:]))
    return "".join(out), changes


def _splits(question: str, code: str):
    """(whole, part, the ways the part is written) for each Turkish decimal of the question."""
    for whole, part in dict.fromkeys(re.findall(r"(?<![\d.,(])(\d+),(\d+)(?![\d,])", _FORMULA.sub(" ", question))):
        short = part.rstrip("0")                              # 12,50 also becomes Rational(12, 5)
        yield whole, part, f"(?:{part}|{short})" if short else part


def split_numbers(question: str, code: str | None) -> list[str]:
    """Turkish decimals of the question that the program split at the comma: ["8,4 → 8 ve 4"].

    Only a pair in parentheses counts, as in Rational(8, 4); a comment may quote the question's number.
    """
    if not code:
        return []
    code = re.sub(r"#.*", "", code)
    return [f"{whole},{part} → {whole} ve {part}" for whole, part, ways in _splits(question, code)
            if re.search(rf"\(\s*{whole}\s*,\s*{ways}\s*\)", code)]


def repair_split(question: str, code: str) -> tuple[str, list[str]]:
    """Put decimals back together that the program split: Rational(8, 4) → Rational('8.4') for the question's 8,4.

    Applies only to numbers written with a comma in the question, so a real fraction such as Rational(1, 3)
    stays. No model and no answer key is involved.
    """
    fixed = []
    for whole, part, ways in _splits(question, code):
        code, count = re.subn(rf"\b(Rational|Fraction)\(\s*{whole}\s*,\s*{ways}\s*\)", rf"\1('{whole}.{part}')", code)
        if count:
            fixed.append(f"{whole},{part}")
    return code, fixed


_KEYWORD_ASSIGNED = re.compile(rf"^[ \t]*({'|'.join(k for k in keyword.kwlist if k.islower())})[ \t]*=(?!=)", re.MULTILINE)


def repair_names(code: str) -> tuple[str, list[str]]:
    """Rename variables that are Python keywords: elif = 1.3 → elif_ = 1.3.

    Elif is a common Turkish name, and a program that names a variable after the person stops with a syntax
    error. Only a program that does not parse is touched, and only when it parses afterwards.
    """
    def parses(text: str) -> bool:
        try:
            ast.parse(text)
        except (SyntaxError, ValueError):
            return False
        return True

    names = list(dict.fromkeys(_KEYWORD_ASSIGNED.findall(code)))
    if not names or parses(code):
        return code, []
    renamed = re.sub(rf"(?<![\w'\"])({'|'.join(names)})(?!\w)", r"\1_", code)
    return (renamed, names) if parses(renamed) else (code, [])
