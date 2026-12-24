"""Normalize answer strings, with Turkish number formats in mind.

Turkish writes 3,5 for 3.5 and 1.250 for 1250. A model may follow either
convention, so an ambiguous string ("1.250", "1,250") yields its Turkish and its
English reading, and a percentage ("%25") yields 25 and 25/100. The verifier
chooses between them without looking at the answer key (see number_convention(),
asks_for_percent() and verify.verify()). Gold answers are stored in a single
canonical form (dot decimals, no thousands separators, LaTeX for expressions)
and only have their wrappers removed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_NUMBER = r"[+-]?\d[\d.,]*"
# A number followed by a unit or a counted noun: "25 TL'dir", "12 km/saat", "15 kasa", "864 in^2".
_WORD = r"[^\W\d_]+(?:[/'’.][^\W\d_]*)*(?:\^\{?[23]\}?|[²³])?"
_NUMBER_WITH_UNIT = re.compile(rf"^(?P<num>{_NUMBER})\s*(?P<unit>°|{_WORD}(?:\s+{_WORD}){{0,3}})$")
_UNIT_LETTERS = {"m", "g", "l", "L", "s", "h"}       # one-letter words that are units, not variables
_MATH_WORDS = {"pi", "sqrt", "log", "ln", "sin", "cos", "tan", "cot", "sec", "csc", "exp", "mod"}
_CURRENCY = re.compile(r"^(?:\\?\$|₺|€|£)\s*|\s*(?:\\?\$|₺|€|£)$")
_TEXT_UNIT = re.compile(r"\s*\\(?:text|mathrm|mbox)\{[^{}]*\}(?:\^\{?[23]\}?|[²³])?$")
# How a PoT program prints a SymPy interval: Interval.open(-sqrt(3), sqrt(3)) means (-√3, √3).
_SYMPY_INTERVAL = re.compile(r"^Interval(?:\.(?P<kind>open|Lopen|Ropen))?\((?P<low>.+),\s*(?P<high>.+)\)$")
_INTERVAL_BRACKETS = {None: "[]", "open": "()", "Lopen": "(]", "Ropen": "[)"}
# ...and the solution of a < x < b as (a < x) & (x < b)
_SYMPY_AND = re.compile(r"^\((?P<low>[^()&|]+?)\s*(?P<op1><=?)\s*(?P<var>[a-zA-Z])\)\s*&\s*"
                        r"\((?P=var)\s*(?P<op2><=?)\s*(?P<high>[^()&|]+?)\)$")
_TURKISH_SUFFIX = re.compile(r"^(?P<num>" + _NUMBER + r")['’][a-zçğıöşü]+$", re.IGNORECASE)
_PERCENT = re.compile(r"^(?:%\s*(?P<a>" + _NUMBER + r")|(?P<b>" + _NUMBER + r")\s*%)$")
_ASSIGNMENT = re.compile(r"^(?:[a-zA-Z](?:_\{?\w+\}?)?|Ç\.?\s*K\.?)\s*=\s*(?P<rhs>[^=]+)$")   # Ç.K. = {...}
_CHOICE = re.compile(r"^\(?(?P<letter>[A-Ea-e])\)?[.)]?$")
_OR_WORDS = re.compile(r"\s+(?:veya|ya da|yahut|ve|or|and)\s+", re.IGNORECASE)   # "4 ve 20" lists solutions


@dataclass
class Normalized:
    candidates: list[str]
    ambiguous: bool = False          # Turkish and English readings disagree (or a percent: 25 or 25/100)
    notes: list[str] = field(default_factory=list)
    # What an ambiguous answer can mean: {"tr": ..., "en": ...} for a number like "1.250",
    # {"yuzde": "25", "oran": "25/100"} for a percentage.
    readings: dict[str, str] | None = None


# A number as written in running text, never a piece of a longer one.
_TEXT_NUMBER = re.compile(r"(?<![\d.,])\d[\d.,]*\d|(?<![\d.,])\d")


def _convention_of(token: str) -> str | None:
    """The writing convention a number token can only belong to: "tr", "en", or None when it fits both
    ("1.250", "1,250") or is not a well-formed number (a list like "1,2,3", a date like "22.10.2026")."""
    if "." in token and "," in token:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+,\d+", token):
            return "tr"                                                  # 1.250,75
        return "en" if re.fullmatch(r"\d{1,3}(?:,\d{3})+\.\d+", token) else None   # 1,250.75
    if "," in token:
        if re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}", token):
            return "en"                                                  # 1,250,000
        if re.fullmatch(r"\d+,\d+", token) and not re.fullmatch(r"\d{1,3},\d{3}", token):
            return "tr"                                                  # 3,5 · 2,75 · 3,1416
        return None
    if "." in token:
        if re.fullmatch(r"\d{1,3}(?:\.\d{3}){2,}", token):
            return "tr"                                                  # 1.250.000
        if re.fullmatch(r"\d+\.\d+", token) and not re.fullmatch(r"\d{1,3}\.\d{3}", token):
            return "en"                                                  # 3.5 · 0.25 · 3.14159
    return None


def number_convention(text: str) -> str | None:
    """The number-writing convention a solution shows, from its unambiguous numbers.

    "3,5" or "1.250.000" is Turkish, "3.5" or "1,250,000" English. Returns "tr" or "en" when the text
    has evidence of one convention only, None when it has none or both. A number directly inside
    brackets, like the coordinate in "(3,5)", is not evidence; "2{,}5" (LaTeX) is a Turkish decimal.
    """
    text = text.replace("{,}", ",")
    found = set()
    for match in _TEXT_NUMBER.finditer(text):
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end()] if match.end() < len(text) else ""
        if (before and before in "([{") or (after and after in ")]}"):
            continue
        convention = _convention_of(match.group(0))
        if convention:
            found.add(convention)
    return found.pop() if len(found) == 1 else None


_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
_ASKS_PERCENT = re.compile(r"yüzde\s+kaç|kaç\s+yüzde|yüzdesi|yüzde\s+olarak|percent", re.IGNORECASE)


def asks_for_percent(question: str) -> bool:
    """Whether the question asks for a percentage ("yüzde kaçı", "what percent"), so that the answer
    "%25" means 25; otherwise it asks for a ratio or a probability and "%25" means 25/100.

    Only the asking part counts, from the first sentence with a question mark (or the last sentence) to
    the end: "İndirim yüzdesi 20'dir. Fiyat kaç TL olur?" gives a percentage but does not ask for one.
    """
    sentences = _SENTENCE_END.split(question.strip())
    start = next((i for i, sentence in enumerate(sentences) if "?" in sentence), len(sentences) - 1)
    return _ASKS_PERCENT.search(" ".join(sentences[start:])) is not None


def strip_wrappers(text: str) -> str:
    """Remove math delimiters, \\boxed{}, Markdown emphasis and trailing punctuation."""
    s = text.strip()
    s = re.sub(r"^\*\*|\*\*$", "", s).strip()
    for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
        if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
            s = s[len(left): len(s) - len(right)].strip()
    boxed = _unwrap_command(s, r"\boxed") or _unwrap_command(s, r"\fbox")
    if boxed is not None:
        s = boxed.strip()
    s = s.rstrip(".。").strip()
    return s


def _unwrap_command(s: str, command: str) -> str | None:
    """Return the argument of `command{...}` when it spans the whole string."""
    if not s.startswith(command + "{") or not s.endswith("}"):
        return None
    depth = 0
    for i, ch in enumerate(s[len(command):], start=len(command)):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[len(command) + 1: i] if i == len(s) - 1 else None
    return None


def _brace_frac_arguments(s: str) -> str:
    """\\frac34, \\frac 34 and \\frac9{19} -> \\frac{3}{4}, \\frac{9}{19} (LaTeX takes one token)."""
    out, i = [], 0
    while (j := s.find(r"\frac", i)) != -1:
        out.append(s[i:j + 5])
        k = j + 5
        args = []
        for _ in range(2):
            while k < len(s) and s[k] == " ":
                k += 1
            if k < len(s) and s[k] == "{":
                depth, start = 0, k
                while k < len(s):
                    depth += {"{": 1, "}": -1}.get(s[k], 0)
                    k += 1
                    if depth == 0:
                        break
                args.append(s[start:k])
            elif k < len(s):
                args.append("{" + s[k] + "}")
                k += 1
        out.append("".join(args))
        i = k
    out.append(s[i:])
    return "".join(out)


def clean_latex(s: str) -> str:
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = _brace_frac_arguments(s)
    s = re.sub(r"√\s*(\d+|[a-zA-Z])", r"\\sqrt{\1}", s)      # 11√2 -> 11\sqrt{2}
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)   # \sqrt2 -> \sqrt{2}
    s = re.sub(r",\s*\\(?:\s|;|:|quad|qquad)\s*", ", ", s)      # "-6,\ 20" lists two values, it is not -6,20
    s = re.sub(r"\\(?:left|right|displaystyle|!|,|;|:|\s)", "", s)
    s = re.sub(r"\^\{?\\circ\}?", "", s)
    s = re.sub(r"\^\{?\\(?:text|mathrm)\{(?:st|nd|rd|th)\}\}?", "", s)   # 12^{\text{th}} -> 12
    s = re.sub(r"\\(?:text|mathrm|textbf|mbox)\{([^{}]*)\}", r"\1", s)
    s = s.replace(r"\%", "%").replace("−", "-").replace("·", "*").replace("×", "*")
    return re.sub(r"\s+", " ", s).strip()


def number_readings(token: str) -> tuple[list[str], bool]:
    """Canonical decimal readings of a number token and whether they disagree.

    An ambiguous token gives its Turkish reading first and its English reading second.

    >>> number_readings("3,5")
    (['3.5'], False)
    >>> number_readings("1.250")
    (['1250', '1.250'], True)
    """
    sign = "-" if token.startswith("-") else ""
    body = token.lstrip("+-")
    has_dot, has_comma = "." in body, "," in body
    if has_dot and has_comma:
        if body.rfind(",") > body.rfind("."):          # 1.250,75 (Turkish)
            return [sign + body.replace(".", "").replace(",", ".")], False
        return [sign + body.replace(",", "")], False   # 1,250.75 (English)
    if has_comma:
        if re.fullmatch(r"\d{1,3}(,\d{3})+", body):
            if body.count(",") > 1:                    # 1,250,000 can only be English
                return [sign + body.replace(",", "")], False
            return [sign + body.replace(",", "."), sign + body.replace(",", "")], True
        return [sign + body.replace(",", ".")], False  # 3,5 -> 3.5
    if has_dot and re.fullmatch(r"\d{1,3}(\.\d{3})+", body):
        if body.count(".") > 1:                        # 1.250.000 can only be Turkish
            return [sign + body.replace(".", "")], False
        return [sign + body.replace(".", ""), sign + body], True
    return [sign + body], False


def normalize_gold(text: str) -> str:
    """Gold answers are already canonical; only wrappers and `x =` are removed."""
    s = clean_latex(strip_wrappers(text))
    assignment = _ASSIGNMENT.match(s)
    return assignment["rhs"].strip() if assignment else s


def _sympy_latex(arg: str) -> str:
    arg = re.sub(r"sqrt\(([^()]*)\)", r"\\sqrt{\1}", arg.strip())
    return re.sub(r"\bpi\b", r"\\pi", re.sub(r"\boo\b", r"\\infty", arg))


def _sympy_interval(s: str) -> str | None:
    """LaTeX for an interval as SymPy prints it, so that it compares with the gold."""
    match = _SYMPY_INTERVAL.match(s)
    if match:
        left, right = _INTERVAL_BRACKETS[match["kind"]]
        return f"{left}{_sympy_latex(match['low'])}, {_sympy_latex(match['high'])}{right}"
    match = _SYMPY_AND.match(s)
    if match:
        op1, op2 = (r"\le" if op == "<=" else "<" for op in (match["op1"], match["op2"]))
        return f"{_sympy_latex(match['low'])} {op1} {match['var']} {op2} {_sympy_latex(match['high'])}"
    return None


def _is_unit(words: str) -> bool:
    """Words after a number are a unit unless they could be math: a variable or a function."""
    for word in re.split(r"[\s/]+", words):
        bare = re.sub(r"['’.].*|\^.*|[²³°]", "", word)
        if bare and ((len(bare) == 1 and bare not in _UNIT_LETTERS) or bare.lower() in _MATH_WORDS):
            return False
    return True


_WORDS = re.compile(r"(?<![\\\w])[^\W\d_]{3,}")
_SENTENCE_NUMBER = re.compile(r"(?<![\w.,])[+-]?\d+(?:[.,]\d+)*(?:/\d+)?(?![\d\w])")


def _number_in_sentence(s: str) -> str | None:
    """The answer of a program that prints a sentence: "Toplam harcanan para: 3200" -> "3200".

    Only a sentence (two or more words) with exactly one number is read; with several numbers the text
    after the last colon must have exactly one. LaTeX and formulas are never sentences.
    """
    words = [w for w in _WORDS.findall(s) if w.lower() not in _MATH_WORDS]
    if len(words) < 2 or re.search(r"[\\=^{}<>|&()\[\]]", s):
        return None
    for part in (s, s.rpartition(":")[2] if ":" in s else ""):
        numbers = _SENTENCE_NUMBER.findall(part)
        if len(numbers) == 1:
            return numbers[0]
    return None


def normalize_answer(text: str, answer_type: str | None = None) -> Normalized:
    """Turn a model's final answer into one or more canonical candidates."""
    notes: list[str] = []
    s = strip_wrappers(text)
    unit = _TEXT_UNIT.search(s)
    if unit and re.search(r"\d", s[:unit.start()]):     # "\frac{20000}{\pi} \text{ m}^2"
        s = s[:unit.start()]
        notes.append("birim kaldırıldı")
    s = clean_latex(s)
    without_currency = _CURRENCY.sub("", s)
    if without_currency != s:
        s = without_currency
        notes.append("birim kaldırıldı")

    if answer_type == "choice":
        choice = _CHOICE.match(s)
        if choice:
            return Normalized([choice["letter"].upper()], notes=["şık"])

    interval = _sympy_interval(s)
    if interval:
        return Normalized([interval], notes=notes + ["SymPy aralığı"])

    sentence = _number_in_sentence(s)
    if sentence is not None:
        s = sentence
        notes.append("cümleden alındı")

    assignment = _ASSIGNMENT.match(s)
    if assignment and not _OR_WORDS.search(s):
        s = assignment["rhs"].strip()
        notes.append("atama kaldırıldı")

    if _OR_WORDS.search(s):
        parts = [normalize_answer(p).candidates[0] for p in _OR_WORDS.split(s) if p.strip()]
        return Normalized(["{" + ", ".join(parts) + "}"], notes=notes + ["çoklu cevap"])

    percent = _PERCENT.match(s)
    if percent:
        value = number_readings(percent["a"] or percent["b"])[0][0]
        return Normalized([value, f"{value}/100"], ambiguous=True, notes=notes + ["yüzde"],
                          readings={"yuzde": value, "oran": f"{value}/100"})

    for pattern, note in ((_NUMBER_WITH_UNIT, "birim kaldırıldı"), (_TURKISH_SUFFIX, "ek kaldırıldı")):
        match = pattern.match(s)
        if match and (pattern is not _NUMBER_WITH_UNIT or _is_unit(match["unit"])):
            s = match["num"]
            notes.append(note)
            break

    if re.fullmatch(_NUMBER, s):
        readings, ambiguous = number_readings(s)
        if ambiguous:
            notes.append("sayı biçimi belirsiz")
            return Normalized(readings, ambiguous=True, notes=notes, readings={"tr": readings[0], "en": readings[1]})
        return Normalized(readings, notes=notes)

    # Expressions: a comma followed by a digit inside a number is a Turkish decimal
    # only when the expression has no other commas (tuples, sets, intervals use them).
    if "," in s and not re.search(r"[(\[{]", s) and re.fullmatch(r"[\d\s,+\-*/^.√πa-zA-Z\\{}]+", s):
        readings = [re.sub(r"(\d),(\d)", r"\1.\2", s)]
        if readings[0] != s:
            notes.append("ondalık virgül")
        return Normalized(readings, notes=notes)
    return Normalized([s], notes=notes)
