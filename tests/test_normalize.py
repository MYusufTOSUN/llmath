import pytest

from llmath.normalize import (asks_for_percent, normalize_answer, normalize_gold, number_convention,
                              number_readings, strip_wrappers)


@pytest.mark.parametrize("token, readings, ambiguous", [
    ("3,5", ["3.5"], False),
    ("0,75", ["0.75"], False),
    ("1.250,75", ["1250.75"], False),
    ("1,250.75", ["1250.75"], False),
    ("1.250", ["1250", "1.250"], True),
    ("1,250", ["1.250", "1250"], True),
    ("1.250.000", ["1250000"], False),
    ("1,250,000", ["1250000"], False),
    ("-12,5", ["-12.5"], False),
    ("42", ["42"], False),
])
def test_number_readings(token, readings, ambiguous):
    assert number_readings(token) == (readings, ambiguous)


@pytest.mark.parametrize("raw, first", [
    ("25 TL", "25"),
    ("25 TL'dir", "25"),
    ("1.250'dir", "1250"),
    ("12 km/saat", "12"),
    ("45°", "45"),
    ("₺300", "300"),
    ("x = 4", "4"),
    ("$\\frac{1}{2}$", "\\frac{1}{2}"),
    ("\\boxed{\\dfrac{3}{4}}", "\\frac{3}{4}"),
    ("**18**", "18"),
    ("2,4x + 1", "2.4x + 1"),
    ("\\$221", "221"),
    ("221 dollars", "221"),
    ("15 kasa", "15"),
    ("864 in^2", "864"),
    ("4 \\text{ in/s}", "4"),
    ("\\frac{20000}{\\pi} \\text{ m}^2", "\\frac{20000}{\\pi}"),
    ("12^{\\text{th}}", "12"),
    ("11√2", "11\\sqrt{2}"),
])
def test_normalize_first_candidate(raw, first):
    assert normalize_answer(raw).candidates[0] == first


@pytest.mark.parametrize("raw, first", [
    ("Harald'ın ilk albümünün satılan kopya sayısı: 8000.0", "8000.0"),
    ("Toplam harcanan para: 3200", "3200"),
    ("4 haftada yenen yumurta: 28", "28"),                    # the number after the last colon
    ("Bu beherlerden 4.0 dolusu su gerektirecektir.", "4.0"),
    ("Sonuç 3/4 kadar olur", "3/4"),
    ("4 haftada 28 gün vardır", "4 haftada 28 gün vardır"),   # two numbers: not guessed
    ("-6,\\ 20", "-6, 20"),                                    # a list, not a decimal
])
def test_answers_printed_as_a_sentence(raw, first):
    assert normalize_answer(raw).candidates[0] == first


def test_words_that_may_be_math_are_kept():
    assert normalize_answer("2 x").candidates == ["2 x"]
    assert normalize_answer("3 pi").candidates == ["3 pi"]


def test_percent_gives_both_readings():
    result = normalize_answer("%25")
    assert result.candidates == ["25", "25/100"]
    assert "yüzde" in result.notes
    assert result.readings == {"yuzde": "25", "oran": "25/100"}


def test_only_ambiguous_numbers_have_two_readings():
    assert normalize_answer("1.250 TL'dir").readings == {"tr": "1250", "en": "1.250"}
    assert normalize_answer("1,250").readings == {"tr": "1.250", "en": "1250"}
    assert normalize_answer("3,5").readings is None
    assert normalize_answer("1.250,75").readings is None


@pytest.mark.parametrize("text, convention", [
    ("Benzinin litresi 3,5 TL, toplam 2,75 TL eder.", "tr"),
    ("3.5 litres cost 0.25 dollars", "en"),
    ("Toplam 1.250.000 TL", "tr"),
    ("1,250,000 dollars in total", "en"),
    ("1.250,75 TL", "tr"),
    ("$1,250.75", "en"),
    ("$2{,}5 \\cdot 4$", "tr"),                        # LaTeX decimal comma
    ("Cevap 1.250", None),                             # the ambiguous number itself proves nothing
    ("Cevap 1,250", None),
    ("3,5 ile 2.25 toplanır", None),                   # evidence for both conventions
    ("A(3,5) noktası ve [2,7] aralığı", None),         # a coordinate and an interval
    ("Adımlar: 1,2,3 ve tarih 22.10.2026", None),      # a list and a date
    ("48 + 7 = 55", None),
    ("", None),
])
def test_number_convention_uses_unambiguous_numbers_only(text, convention):
    assert number_convention(text) == convention


@pytest.mark.parametrize("question, asks", [
    ("Dişçi, James'in dişlerinin yüzde kaçını tedavi etmiştir?", True),
    ("What percentage of James' teeth does the dentist fix?", True),
    ("Bu olayın olasılığı nedir? Cevabı yüzde olarak yazın.", True),
    ("Bir zar atılıyor. Üst yüze 6 gelme olasılığı kaçtır?", False),
    ("İndirim yüzdesi 20'dir. İndirimli fiyat kaç TL olur?", False),            # given, not asked
    ("50 percent of the deer are bucks. How many bucks are there?", False),
    ("Bu yüzden Arda 12 saksı aldı. Kaç lira ödedi?", False),                    # "bu yüzden" = therefore
    ("Sınıfın kaçta kaçı kızdır", False),
])
def test_asks_for_percent(question, asks):
    assert asks_for_percent(question) is asks


def test_multiple_answers_become_a_set():
    assert normalize_answer("x = 2 veya x = -3").candidates == ["{2, -3}"]


def test_choice_letters_only_for_choice_questions():
    assert normalize_answer("(C)", answer_type="choice").candidates == ["C"]
    assert normalize_answer("e").candidates == ["e"]


def test_gold_is_not_reinterpreted():
    assert normalize_gold("$y = 2x + 3$") == "2x + 3"
    assert normalize_gold("1.25") == "1.25"


def test_strip_wrappers_keeps_inner_braces():
    assert strip_wrappers("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"
    assert strip_wrappers("\\boxed{1}+\\boxed{2}") == "\\boxed{1}+\\boxed{2}"
