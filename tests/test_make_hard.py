"""The automatic check of the machine translations used for the hard training examples."""

import pytest

from training.make_hard import only_prints, translation_problem


@pytest.mark.parametrize("source, target", [
    ("What is $x$ if $n^2 = 144$ and $x$ is 3 more?", "$n^2=144$ ve $x$ 3 fazlaysa $x$ kaçtır? Yani $x$."),
    ("Her team scored $48$ points and the others $3.5$ each, up $20\\%$.", "Takımı 48, diğerleri 3,5 sayı attı; artış %20 oldu bu maçta."),
    ("The midpoint of (7,-6) and (-3,4)?", "(7, -6) ve (-3, 4) noktalarının orta noktası?"),
    ("Solve \\begin{align*}x+y&=3,\\\\x-y&=1.\\end{align*}", "$$\\begin{align*}x+y&=3\\\\x-y&=1\\end{align*}$$ çözünüz"),
    ("Five balls are drawn from the box.", "Kutudan 5 top çekiliyor bu sefer."),
    ("How many 3-digit numbers are there now?", "Kaç tane üç basamaklı sayı vardır?"),
    ("Edges $\\overline{AB}, \\overline{BC},$ meet.", "$\\overline{AB}$ ve $\\overline{BC}$ ayrıtları kesişir."),
])
def test_harmless_differences_pass(source, target):
    assert translation_problem(source, target) == ""


@pytest.mark.parametrize("source, target, problem", [
    ("Find $x$ if $x+2=5$ holds.", "$x+2=6$ ise $x$ kaçtır?", "sayı değişti"),
    ("Find $x$ if $x+2=5$ holds.", "$x-2=5$ ise $x$ kaçtır?", "formül değişti"),
    ("Find the sum of the roots of $(x-6)^2=25$.", "Bu denklemin köklerinin toplamını bulunuz.", "formül değişti"),
    ("Let $a$ and $b$ be integers here.", "$a$ bir tam sayı olsun burada.", "formül değişti"),
    ("Tom has 12 red apples today.", "Tom'un bugün 21 kırmızı elması var.", "sayı değişti"),
    ("Let $a$ be a nonnegative real number.", "$a$ sıfırdan büyük olmayan bir gerçel sayı olsun.", "anlam değişti"),
    ("An obtuse triangle has a side of 5 units.", "Dar açılı bir üçgenin bir kenarı 5 birimdir.", "anlam değişti"),
    ("What is the value of $x$ in the box?", "What is the değeri of $x$ kutuda?", "İngilizce kaldı"),
    ("Find the value of $x$ here now.", "$x$ 的值是多少 bulun lütfen şimdi.", "yabancı yazı"),
])
def test_changed_meaning_is_rejected(source, target, problem):
    assert translation_problem(source, target) == problem


def test_programs_that_only_print_a_number_are_found():
    assert only_prints("```python\nx = 1  # y = 5\nprint(5)\n```")
    assert not only_prints("```python\nx = 2 + 3\nprint(x)\n```")
    assert not only_prints("```python\nprint(2 * 3)\n```")
