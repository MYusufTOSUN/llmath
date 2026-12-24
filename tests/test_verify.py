import pytest

from llmath.verify import solution_text, to_fraction, verify


@pytest.mark.parametrize("gold, pred", [
    ("12/5", "2,4"),                       # Turkish decimal comma
    ("12/5", "\\frac{12}{5}"),
    ("12/5", "2.4"),
    ("1250", "1.250"),                     # Turkish thousands separator
    ("1.25", "1,25"),
    ("25", "%25"),
    ("1/4", "%25"),
    ("48", "48 km/saat"),
    ("300", "300 TL'dir"),
    ("1/3", "0,333"),                      # rounded to three places
    ("\\frac{\\sqrt{3}}{2}", "\\frac{\\sqrt3}{2}"),
    ("\\frac{\\sqrt{3}}{2}", "sqrt(3)/2"),
    ("\\frac{\\sqrt{3}}{2}", "0.8660"),
    ("2x+3", "3 + 2x"),
    ("x^2-1", "(x-1)(x+1)"),
    ("\\{2,-3\\}", "x = -3 veya x = 2"),
    ("\\{4, 20\\}", "4 ve 20"),
    ("\\{4, 20\\}", "Ç.K. = \\{4, 20\\}"),            # Turkish "çözüm kümesi" notation
    ("(3, \\frac{\\pi}{2})", "(3,\\frac{\\pi}{2})"),
    ("11\\sqrt2", "11\\sqrt{2}"),                # LaTeX shorthand without braces
    ("\\frac9{19}", "9/19"),
    ("\\frac 34", "0,75"),
    ("(2, 3)", "2 < x < 3"),                   # interval and inequality, both directions
    ("2 < x < 3", "(2, 3)"),
    ("(3,4]", "3 < x \\le 4"),
    ("(3,4]", "3 < \\lambda \\le 4"),          # \lambda is LaTeX, not Python
    ("(3,4]", "\\lambda \\in (3, 4]"),
    ("221", "\\$221"),                         # dollar amounts in English answers
    ("221", "$221.00"),
    ("2100", "\\$2,100"),
    ("3140", "3.140 kilometre"),
    ("29", "29 sent"),
    ("864", "864 \\text{ in}^2"),
    ("\\frac{20000}{\\pi}", "\\frac{20000}{\\pi} \\text{ m}^2"),
    ("11\\sqrt2", "11√2"),
    ("12", "12^{\\text{th}}"),
    ("3\\pi", "3 pi"),
    ("2x", "2 x"),
    ("(-\\sqrt{3}, \\sqrt{3})", "Interval.open(-sqrt(3), sqrt(3))"),   # SymPy printouts from PoT
    ("[1, 2]", "Interval(1, 2)"),
    ("(3,4]", "Interval.Lopen(3, 4)"),
    ("(2, \\infty)", "Interval.open(2, oo)"),
    ("2", "(" + " + ".join(["1/100"] * 200) + ")"),                      # long but plain arithmetic
    ("(2, 9)", "(2 < x) & (x < 9)"),
    ("\\{-6, 20\\}", "-6,\\ 20"),
    ("21", "Mitchell Liam'dan 21.0 dolar fazla kazandı."),
    ("6 - 5i", "2 - 3*(-1)**(3/4)*sqrt(2) - 3*I + (-1)**(1/4)*sqrt(2)"),   # i in the gold, I from SymPy
])
def test_equivalent_answers_are_correct(gold, pred):
    verdict = verify(gold, pred)
    assert verdict.status == "correct", verdict


@pytest.mark.parametrize("gold, pred", [
    ("12/5", "2,5"),
    ("1/3", "0,33"),                       # two places is not accepted as the exact value
    ("48", "50"),
    ("\\frac{\\sqrt{3}}{2}", "\\frac{\\sqrt{2}}{2}"),
    ("2x+3", "2x-3"),
    ("221", "\\$212"),
    ("6 - 5i", "6 + 5*I"),
    ("(-\\sqrt{3}, \\sqrt{3})", "Interval(-sqrt(3), sqrt(3))"),          # closed is not open
])
def test_wrong_answers_are_incorrect(gold, pred):
    assert verify(gold, pred).status == "incorrect"


def test_missing_answer_is_unparsed():
    verdict = verify("5", None)
    assert (verdict.status, verdict.layer) == ("unparsed", "extraction")


def test_code_like_answer_is_refused():
    verdict = verify("5", "__import__('os').system('dir')")
    assert verdict.status == "unparsed"
    assert verify("5", "lambda: 5").status == "unparsed"
    assert verify("5", "abc " * 100).status == "unparsed"          # long and not plain arithmetic


def test_ambiguity_is_reported():
    assert verify("1250", "1.250").ambiguous_format is True
    assert verify("3.5", "3,5").ambiguous_format is False


@pytest.mark.parametrize("gold, pred, lang, solution, status, rule", [
    # no evidence in the solution: the convention of the question's language
    ("1250", "1.250", "tr", "Cevap: 1.250", "correct", "soru_dili"),
    ("1250", "1.250", "en", "Answer: 1.250", "incorrect", "soru_dili"),
    ("1250", "1,250", "en", "Answer: 1,250", "correct", "soru_dili"),
    ("1250", "1,250", "tr", "Cevap: 1,250", "incorrect", "soru_dili"),
    ("1.25", "1,250", "tr", "Cevap: 1,250", "correct", "soru_dili"),
    # an unambiguous number in the solution outweighs the language
    ("1250", "1,250", "tr", "0.5 * 2500 = 1,250", "correct", "cozum_kaniti"),
    ("1250", "1.250", "en", "0,5 * 2500 = 1.250", "correct", "cozum_kaniti"),
    ("1250", "1.250", "tr", "0.5 * 2500 = 1.250", "incorrect", "cozum_kaniti"),
    # both conventions in the solution: no evidence, so the language decides
    ("1250", "1.250", "tr", "0.5 ve 0,5", "correct", "soru_dili"),
])
def test_ambiguous_number_is_read_by_one_convention(gold, pred, lang, solution, status, rule):
    verdict = verify(gold, pred, solution=solution, lang=lang)
    assert (verdict.status, verdict.number_rule) == (status, rule)
    assert verdict.ambiguous_format and verdict.reading_sensitive   # the other reading flips every one of these


@pytest.mark.parametrize("question, gold, status", [
    ("Dişlerin yüzde kaçı tedavi edildi?", "25", "correct"),
    ("Dişlerin yüzde kaçı tedavi edildi?", "1/4", "incorrect"),
    ("Tura gelme olasılığı kaçtır?", "1/4", "correct"),
    ("Tura gelme olasılığı kaçtır?", "25", "incorrect"),
])
def test_percentage_is_read_by_what_the_question_asks(question, gold, status):
    verdict = verify(gold, "%25", question=question, lang="tr")
    assert (verdict.status, verdict.number_rule, verdict.reading_sensitive) == (status, "soru_ifadesi", True)


@pytest.mark.parametrize("pred", ["1.250", "1,250", "%25"])
def test_the_reading_does_not_depend_on_the_answer_key(pred):
    """Whatever the key is, the same answer is read the same way: only one of its two values is accepted."""
    values = {"1.250": ("1250", "1.25"), "1,250": ("1250", "1.25"), "%25": ("25", "1/4")}[pred]
    for lang, question in (("tr", "Yüzde kaçı?"), ("en", "What is the probability?")):
        accepted = [gold for gold in values
                    if verify(gold, pred, solution=pred, lang=lang, question=question).status == "correct"]
        assert len(accepted) == 1


def test_other_reading_that_changes_nothing_is_not_sensitive():
    verdict = verify("7", "1.250", solution="", lang="tr")   # wrong either way
    assert (verdict.status, verdict.reading_sensitive) == ("incorrect", False)


def test_unambiguous_answers_have_no_reading_rule():
    verdict = verify("3.5", "3,5", solution="3.5", lang="en")
    assert (verdict.status, verdict.number_rule, verdict.reading_sensitive) == ("correct", None, None)


def test_without_language_or_question_both_readings_are_tried():
    """The cascade compares two answers without a question; it must not reject "1.250" against 1250."""
    for gold in ("1250", "1.25"):
        verdict = verify(gold, "1.250")
        assert (verdict.status, verdict.number_rule) == ("correct", None)


def test_program_output_counts_as_evidence():
    text = solution_text("```python\nprint(2500 * Rational(1, 2))\n```", "1.250")
    assert verify("1250", "1.250", solution=text, lang="tr").number_rule == "soru_dili"
    text = solution_text("fiyat = 0.5", "1,250")
    assert verify("1250", "1,250", solution=text, lang="tr").number_rule == "cozum_kaniti"
    assert solution_text(None, None) == ""


def test_to_fraction():
    assert to_fraction("12/5") == to_fraction("2.4")
    assert to_fraction("\\frac{-3}{4}") == to_fraction("-0.75")
    assert to_fraction("x+1") is None
