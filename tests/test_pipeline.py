import pytest

from llmath.config import MODELS
from llmath.guard import protect_numbers, repair_names, repair_split, split_numbers
from llmath.llm import LLMResponse
from llmath.pipeline import deep_spec, solve_events, solve_question
from llmath.stepcheck import check_solution

FAST = MODELS["qwen3-8b"]


@pytest.mark.parametrize("text, expected", [
    ("Litresi 8,4 TL olan benzin", "Litresi 8.4 TL olan benzin"),
    ("Nüfus 12.450 kişi", "Nüfus 12450 kişi"),
    ("Toplam 1.250,75 TL", "Toplam 1250.75 TL"),
    ("Fiyat 3,125 TL", "Fiyat 3.125 TL"),
    ("A(3,5) noktası", "A(3,5) noktası"),                     # a coordinate
    ("1,2,3 sayıları", "1,2,3 sayıları"),
    ("22.10.2026 tarihinde saat 14.30", "22.10.2026 tarihinde saat 14.30"),
    ("$f(x) = 2,5x$ ve 2,5", "$f(x) = 2,5x$ ve 2.5"),         # formulas are left alone
    ("Oran 3.5, uzunluk 1.250 m", "Oran 3.5, uzunluk 1.250 m"),   # the text writes decimals with a dot
    ("4,2 m, 14,2 m ve 7 m", "4.2 m, 14.2 m ve 7 m"),
])
def test_guard_keeps_values_and_changes_only_the_notation(text, expected):
    assert protect_numbers(text)[0] == expected


def test_guard_leaves_english_alone_and_reports_changes():
    assert protect_numbers("12,450 people", "en") == ("12,450 people", [])
    assert [(c.before, c.after) for c in protect_numbers("8,4 ve 12.450")[1]] == [("8,4", "8.4"), ("12.450", "12450")]


def test_split_numbers_are_found_in_the_program():
    assert split_numbers("8,4 litre", "Rational(8, 4)") == ["8,4 → 8 ve 4"]
    assert split_numbers("8,4 litre", "Rational('8.4')") == []
    assert split_numbers("8,4 litre", None) == []
    assert split_numbers("12,50 TL", "Rational(12, 5)") == ["12,50 → 12 ve 50"]
    assert split_numbers("12,05 TL", "Rational(12, 5)") == []
    assert split_numbers("8,4 litre", "x = 84 / 10  # 8,4 litre") == []            # a comment


def test_a_variable_named_elif_is_renamed_and_a_real_elif_stays():
    assert repair_names("ayse = 2\nelif = 3\nprint(ayse + elif)") == ("ayse = 2\nelif_ = 3\nprint(ayse + elif_)", ["elif"])
    branch = "if x == 1:\n    y = 1\nelif x == 2:\n    y = 2"
    assert repair_names(branch) == (branch, [])
    assert repair_names("lambda = symbols('lambda')") == ("lambda_ = symbols('lambda')", ["lambda"])
    assert repair_names("elif = 3\nprint((elif)") == ("elif = 3\nprint((elif)", [])      # still broken, left alone


def test_split_decimals_are_put_back_together_and_real_fractions_stay():
    question = "Metresi 12,50 TL olan kumaştan 8,4 metre alıp 1/3'ünü sattı."
    code = "a = Rational(12, 5) * Rational(8, 4) * Rational(1, 3) * sympy.Rational(12, 50)"
    assert repair_split(question, code) == (
        "a = Rational('12.50') * Rational('8.4') * Rational(1, 3) * sympy.Rational('12.50')", ["12,50", "8,4"])
    assert repair_split("11,5 TL", "Rational(11, 500)") == ("Rational(11, 500)", [])   # not the number itself
    assert repair_split("(8, 4) noktası", "Rational(8, 4)") == ("Rational(8, 4)", [])


def test_pipeline_repairs_the_program_only_with_the_guard_on():
    program = "```python\nfrom sympy import Rational\nprint(Rational(8, 4) * 2)\n```"
    on, off = (solve_question("8,4 litrenin 2 katı?", MODELS["qwen3-8b"], guard=guard, deep=False,
                              stream=fake("\\boxed{16,8}", program)) for guard in (True, False))
    assert (on["label"], on["methods"]["pot"]["repaired"], on["split"]) == ("guvenilir", ["8,4"], [])
    assert (off["label"], off["methods"]["pot"]["repaired"]) == ("supheli", []) and off["split"]


@pytest.mark.parametrize("solution, results", [
    ("Toplam: 12 × 3,5 = 42 TL", [True]),
    ("Toplam: 12 × 3,5 = 43 TL", [False]),
    ("$\\frac{15}{30} \\times 100 = 50\\%$", [True]),
    ("24 / 7 = 3 kalan 3", [True]),
    ("10 / 3 = 3,33", [True]),
    ("10 / 3 ≈ 3", [True]),
    ("15 + 10 = 25 + 5 = 30", [True, True]),                  # running total
    ("1.250 + 750 = 2.000", [True]),                          # Turkish thousands
    ("1,250 + 750 = 2,000", [True]),                          # English thousands
    ("2x + 5 = 15 ve x = 5", []),                             # variables are not checked
    ("f(3) = 9 ve \\sqrt{16} = 4", []),
    ("%30'u 800 = 0,30 × 800", []),
    ("48 : 6 işleminin sonucu 8", []),
])
def test_step_check_only_speaks_about_plain_arithmetic(solution, results):
    assert [c.ok for c in check_solution(solution)] == results


def test_step_check_gives_the_step_and_the_right_value():
    check = check_solution("İlk adım.\n\n3 × 4 = 12\n\n12 + 5 = 18")[1]
    assert (check.step, check.ok, check.expected) == (3, False, "17")


def fake(*replies):
    """A model that gives these replies in turn and remembers what it was asked."""
    asked, queue = [], list(replies)

    def stream(spec, messages):
        asked.append((spec, messages))
        text = queue.pop(0)
        yield "text", text
        yield "done", LLMResponse(text, None, 1, 1, 1000, 0.0, "stop")
    stream.asked = asked
    return stream


def program(line):
    return f"```python\n{line}\n```"


def test_two_agreeing_methods_are_trusted_without_a_third_call():
    stream = fake("6 × 7 = 42\n\n\\boxed{42}", program("print(6*7)"))
    outcome = solve_question("6 çarpı 7?", FAST, stream=stream)
    assert (outcome["answer"], outcome["label"], outcome["votes"]) == ("42", "guvenilir", ["cot", "pot"])
    assert len(stream.asked) == 2 and outcome["checks"][0]["ok"]


def test_only_the_program_sees_the_rewritten_numbers():
    stream = fake("\\boxed{16.8}", program("print(8.4*2)"))
    outcome = solve_question("2 litre benzin, litresi 8,4 TL?", FAST, stream=stream)
    assert "8,4" in stream.asked[0][1][1]["content"] and "8.4" in stream.asked[1][1][1]["content"]
    assert outcome["changes"] == [{"before": "8,4", "after": "8.4"}]
    stream = fake("\\boxed{16.8}", program("from sympy import Rational\nprint(Rational(8, 4)*2)"), "\\boxed{16.8}")
    outcome = solve_question("2 litre benzin, litresi 8,4 TL?", FAST, guard=False, stream=stream)
    assert outcome["split"] == ["8,4 → 8 ve 4"] and outcome["changes"] == []


def test_disagreement_asks_the_thinking_mode_and_two_of_three_decide():
    stream = fake("\\boxed{41}", program("print(42)"), "\\boxed{42}")
    outcome = solve_question("6 çarpı 7?", FAST, stream=stream)
    assert stream.asked[2][0].think is True
    assert (outcome["answer"], outcome["label"], outcome["votes"]) == ("42", "guvenilir", ["deep", "pot"])


def test_three_different_answers_are_doubtful():
    outcome = solve_question("?", FAST, stream=fake("\\boxed{1}", program("print(2)"), "\\boxed{3}"))
    assert (outcome["answer"], outcome["label"]) == ("3", "supheli")
    outcome = solve_question("?", FAST, deep=False, stream=fake("\\boxed{1}", program("print(2)")))
    assert (outcome["answer"], outcome["label"], outcome["votes"]) == ("1", "supheli", ["cot"])


def test_a_failing_program_goes_back_with_its_error():
    stream = fake("\\boxed{4}", program("print(1/0)"), program("print(4)"))
    events = list(solve_events("2+2?", FAST, stream=stream))
    assert [e["round"] for e in events if e["type"] == "retry"] == [1]
    assert "ZeroDivisionError" in stream.asked[2][1][-1]["content"]
    assert events[-1]["outcome"]["methods"]["pot"]["rounds"] == 1 and events[-1]["outcome"]["label"] == "guvenilir"


def test_no_answer_at_all_is_doubtful():
    outcome = solve_question("?", FAST, max_rounds=0, stream=fake("", "", ""))
    assert (outcome["answer"], outcome["label"], outcome["votes"]) == (None, "supheli", [])


def test_deep_spec_is_the_same_model_thinking():
    assert deep_spec(FAST).key == "qwen3-8b-think"
    assert deep_spec(MODELS["qwen3-8b-think"]) is None and deep_spec(MODELS["llama3.1-8b"]) is None
