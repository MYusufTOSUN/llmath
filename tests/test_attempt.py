import pytest

from llmath.attempt import check_attempt, solutions


def first(text):
    return check_attempt(text)["first"]


@pytest.mark.parametrize("text, wrong", [
    ("2x + 5 = 15\n2x = 10\nx = 5", None),
    ("2x + 5 = 15\n2x = 20\nx = 10", 2),                      # only the first error is reported
    ("2x + 5 = 15 ⇒ 2x = 10 ⇒ x = 4", 1),
    ("3(x - 2) = 12\n3x - 6 = 12\n3x = 18\nx = 18/3 = 6", None),
    ("x² - 5x + 6 = 0\n(x - 2)(x - 3) = 0\nx = 2 veya x = 3", None),
    ("x^2 - 5x + 6 = 0\n(x - 2)(x - 3) = 0\nx1 = 2\nx2 = 3", None),
    ("x^2 - 5x + 6 = 0\n(x + 2)(x + 3) = 0", 2),
    ("x^2 = 9\nx = 3", None),                                  # one of the roots is not an error by itself
    ("0,5x = 4\nx = 8", None),
    ("x/4 + 1 = 3\nx + 4 = 12\nx = 8", None),
    ("x + y = 5\ny = 5 - x", None),                             # two unknowns: not checked
    ("3 kg × 12,50 = 37,50 TL\n100 - 37,50 = 63,50", 2),
    ("Yaşına x diyelim.\nx + 4 = 2x - 6\nx = 10", None),
])
def test_first_wrong_line(text, wrong):
    assert first(text) == wrong


def test_message_and_answer():
    result = check_attempt("2x + 5 = 15\n2x = 20\nx = 10")
    assert "x = 5" in result["lines"][1]["notes"][0] and "x = 10" in result["lines"][1]["notes"][0]
    assert result["answer"] == "10" and result["lines"][0]["kind"] is None


@pytest.mark.parametrize("text", ["x = __import__('os')", "x^99 = 2", "9^9^9 x = 1", "sin(x) = 1", "x", "= 5", "x = x",
                                  "((((x = 1", "1/x = 2", "x = 1/0", "x" * 500 + " = 1"])
def test_anything_else_is_left_alone(text):
    assert solutions(text) is None
