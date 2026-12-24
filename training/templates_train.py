"""Training questions in Turkish with a correct SymPy program for each.

None of these situations appears in the evaluation sets: the number-format set (grocer, fuel, exam
average, bottles, discount, garden, income, population), the fabric set and the P3 templates are left out
on purpose, so an improvement there is not memory (make_data.py checks this).

A template is (text variants, numbers, program lines). Numbers: ("d", low, high) one decimal place,
("e", low, high) two places, ("i", low, high) a whole number, ("t", low, high) a large number written with
a thousands dot. In a program a decimal is always Rational('8.4') and a large number has no separator.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from sympy import Rational

from llmath.templates import tr_number


@dataclass(frozen=True)
class Item:
    template: str
    text: str
    program: str


T: dict[str, tuple[list[str], dict[str, tuple], list[str]]] = {
    # --- ondalık sayılarla çarpma, toplama, bölme
    "boya": (["Bir metrekare duvar için {boya} litre boya gerekiyor. {alan} metrekarelik bir duvar için kaç litre boya gerekir?",
              "Boyacı her metrekareye {boya} litre boya kullanıyor. Alanı {alan} m² olan duvarı boyamak için kaç litre boya harcar?"],
             {"boya": ("e", 0, 1), "alan": ("d", 12, 60)}, ["toplam = boya * alan"]),
    "kargo": (["Bir kargo şirketi ilk kilogram için {ilk} TL, sonraki her kilogram için {ek} TL alıyor. {kg} kg'lık bir paket için kaç TL ödenir?",
               "Kargoda ilk kilogram {ilk} TL, ek her kilogram {ek} TL'dir. {kg} kilogramlık paketin ücreti kaç TL'dir?"],
              {"ilk": ("d", 30, 80), "ek": ("d", 4, 15), "kg": ("i", 3, 14)}, ["ucret = ilk + ek * (kg - 1)"]),
    "maas_saat": (["Saat ücreti {saatlik} TL olan bir işçi bir haftada {sure} saat çalışıyor. Haftalık kazancı kaç TL'dir?",
                   "Bir garson saatte {saatlik} TL kazanıyor. {sure} saat çalıştığında kaç TL alır?"],
                  {"saatlik": ("d", 90, 260), "sure": ("d", 12, 48)}, ["kazanc = saatlik * sure"]),
    "elektrik": (["Elektriğin birim fiyatı {birim} TL, bir evin aylık tüketimi {kwh} kWh'tir. {sabit} TL sabit ücretle birlikte fatura kaç TL olur?"],
                 {"birim": ("e", 1, 4), "kwh": ("i", 90, 420), "sabit": ("d", 10, 40)}, ["fatura = birim * kwh + sabit"]),
    "su_deposu": (["Bir depoda {dolu} litre su var. Depodan her gün {gunluk} litre su kullanılıyor. {gun} gün sonra depoda kaç litre su kalır?",
                   "İçinde {dolu} litre su bulunan depodan günde {gunluk} litre harcanıyor. {gun} günün sonunda kalan su kaç litredir?"],
                  {"dolu": ("d", 300, 900), "gunluk": ("d", 6, 24), "gun": ("i", 3, 12)}, ["kalan = dolu - gunluk * gun"]),
    "kosu": (["Bir koşucu pazartesi {a} km, salı {b} km, çarşamba {c} km koşuyor. Üç günde toplam kaç km koşmuştur?",
              "Elif üç gün boyunca sırasıyla {a} km, {b} km ve {c} km yürüdü. Toplam kaç kilometre yürümüştür?"],
             {"a": ("d", 2, 12), "b": ("d", 2, 12), "c": ("d", 2, 12)}, ["toplam = a + b + c"]),
    "ip": (["{ip} metrelik bir ipten her biri {parca} metre olan {adet} parça kesiliyor. Geriye kaç metre ip kalır?",
            "Uzunluğu {ip} m olan bir halattan {adet} tane {parca} m'lik parça kesiliyor. Kalan halat kaç metredir?"],
           {"ip": ("d", 40, 90), "parca": ("d", 1, 6), "adet": ("i", 3, 6)}, ["kalan = ip - parca * adet"]),
    "doviz": (["1 euro {kur} TL iken {euro} euro bozduran biri kaç TL alır?",
               "Döviz bürosunda 1 euro {kur} TL'dir. {euro} euronun karşılığı kaç TL'dir?"],
              {"kur": ("e", 38, 62), "euro": ("i", 20, 400)}, ["tl = kur * euro"]),
    "doviz_ters": (["1 dolar {kur} TL'dir. {tl} TL ile kaç dolar alınabilir? Sonucu kesir ya da ondalık olarak ver."],
                   {"kur": ("d", 30, 55), "tl": ("i", 200, 900)}, ["dolar = tl / kur"]),
    "sicaklik": (["Sabah {sabah} derece olan hava sıcaklığı öğlene kadar {artis} derece artıyor, akşama kadar {azalis} derece azalıyor. Akşam sıcaklık kaç derecedir?"],
                 {"sabah": ("d", 4, 15), "artis": ("d", 3, 12), "azalis": ("d", 1, 9)}, ["aksam = sabah + artis - azalis"]),
    "ilac": (["Bir şurup her öğünde {doz} ml içiliyor. Günde {ogun} öğün kullanan bir hasta {gun} günde kaç ml şurup içer?"],
             {"doz": ("d", 2, 9), "ogun": ("i", 2, 4), "gun": ("i", 4, 12)}, ["toplam = doz * ogun * gun"]),
    "cevre": (["Bir üçgenin kenarları {a} cm, {b} cm ve {c} cm'dir. Üçgenin çevresi kaç cm'dir?"],
              {"a": ("d", 6, 9), "b": ("d", 6, 9), "c": ("d", 6, 9)}, ["cevre = a + b + c"]),
    "kare": (["Bir kenarı {kenar} cm olan karenin alanı ile çevresinin sayısal değerleri toplamı kaçtır?"],
             {"kenar": ("d", 2, 15)}, ["alan = kenar ** 2", "cevre = 4 * kenar", "toplam = alan + cevre"]),
    "ucgen_alan": (["Tabanı {taban} cm, bu tabana ait yüksekliği {yukseklik} cm olan üçgenin alanı kaç cm²'dir?"],
                   {"taban": ("d", 4, 20), "yukseklik": ("d", 3, 16)}, ["alan = taban * yukseklik / 2"]),
    "kutu": (["Boyutları {en} cm, {boy} cm ve {h} cm olan dikdörtgenler prizması biçimindeki kutunun hacmi kaç cm³'tür?"],
             {"en": ("d", 2, 12), "boy": ("d", 2, 12), "h": ("i", 3, 15)}, ["hacim = en * boy * h"]),
    "hiz": (["Saatte {hiz} km hızla giden bir bisikletli {sure} saatte kaç km yol alır?",
             "Bir tekne saatte {hiz} km hızla {sure} saat ilerliyor. Kaç kilometre yol gitmiştir?"],
            {"hiz": ("d", 8, 30), "sure": ("d", 1, 6)}, ["yol = hiz * sure"]),
    "hiz_bul": (["Bir yürüyüşçü {yol} km'lik yolu {sure} saatte tamamlıyor. Ortalama hızı saatte kaç km'dir?"],
                {"yol": ("d", 6, 30), "sure": ("d", 1, 6)}, ["hiz = yol / sure"]),
    "tarif": (["Bir kek tarifinde {kisi} kişi için {un} su bardağı un kullanılıyor. Aynı tarif {yeni} kişi için yapılırsa kaç su bardağı un gerekir?"],
              {"kisi": ("i", 3, 8), "un": ("d", 1, 6), "yeni": ("i", 9, 24)}, ["gereken = un / kisi * yeni"]),
    "agirlik": (["Boş ağırlığı {bos} kg olan bir kasaya her biri {paket} kg gelen {adet} paket konuyor. Dolu kasa kaç kg gelir?"],
                {"bos": ("d", 1, 5), "paket": ("d", 0, 3), "adet": ("i", 6, 30)}, ["dolu = bos + paket * adet"]),
    "kitap": (["Tanesi {kitap} TL olan kitaptan {a} tane, tanesi {defter} TL olan defterden {b} tane alan bir öğrenci {para} TL verirse kaç TL para üstü alır?"],
              {"kitap": ("d", 60, 120), "a": ("i", 2, 3), "defter": ("d", 15, 45), "b": ("i", 2, 5), "para": ("i", 700, 1000)},
              ["tutar = kitap * a + defter * b", "para_ustu = para - tutar"]),
    "taksi": (["Bir takside açılış ücreti {acilis} TL, kilometre ücreti {km_ucreti} TL'dir. {km} km'lik bir yolculuk kaç TL tutar?",
               "Taksimetre {acilis} TL ile açılıyor ve her kilometrede {km_ucreti} TL ekliyor. {km} km giden yolcu kaç TL öder?"],
              {"acilis": ("d", 20, 45), "km_ucreti": ("d", 12, 30), "km": ("d", 2, 25)}, ["ucret = acilis + km_ucreti * km"]),
    "taksi_ters": (["Taksi açılış ücreti {acilis} TL, kilometre ücreti {km_ucreti} TL'dir. {odenen} TL ödeyen yolcu kaç km gitmiştir? Sonucu kesir ya da ondalık olarak ver."],
                   {"acilis": ("d", 20, 40), "km_ucreti": ("d", 12, 28), "odenen": ("i", 90, 400)}, ["km = (odenen - acilis) / km_ucreti"]),
    "altin": (["Gramı {gram_fiyat} TL olan altından {gram} gram alan biri {iscilik} TL de işçilik ödüyor. Toplam kaç TL öder?"],
              {"gram_fiyat": ("t", 10000, 60000), "gram": ("d", 2, 9), "iscilik": ("i", 100, 900)}, ["toplam = gram_fiyat * gram + iscilik"]),
    "buyume": (["Boyu {boy} cm olan bir fidan her ay {aylik} cm uzuyor. {ay} ay sonra boyu kaç cm olur?"],
               {"boy": ("d", 20, 90), "aylik": ("d", 1, 7), "ay": ("i", 3, 18)}, ["yeni_boy = boy + aylik * ay"]),
    "karisik_uc": (["Bir aşçı {a} kg pirinç, {b} kg mercimek ve {c} kg bulguru karıştırıp eşit olarak {torba} torbaya paylaştırıyor. Her torbada kaç kg karışım olur?"],
                   {"a": ("d", 2, 12), "b": ("d", 2, 12), "c": ("d", 2, 12), "torba": ("i", 3, 9)}, ["toplam = a + b + c", "bir_torba = toplam / torba"]),
    "faiz": (["{ana} TL, yıllık %{oran} basit faizle {yil} yıl bankada kalıyor. Kazanılan faiz kaç TL'dir?"],
             {"ana": ("t", 10000, 90000), "oran": ("d", 8, 48), "yil": ("i", 2, 5)}, ["faiz = ana * oran / 100 * yil"]),
    "zam": (["Aylık {kira} TL olan bir kiraya %{oran} zam yapılıyor. Yeni kira kaç TL olur?"],
            {"kira": ("t", 10000, 40000), "oran": ("d", 5, 60)}, ["yeni_kira = kira * (1 + oran / 100)"]),
    "nota": (["Bir öğrencinin yazılısı {yazili}, sözlüsü {sozlu} puandır. Yazılının ağırlığı %{w}, sözlünün ağırlığı kalan orandır. Dönem puanı kaçtır?"],
             {"yazili": ("d", 40, 95), "sozlu": ("d", 40, 95), "w": ("i", 55, 80)}, ["puan = yazili * Rational(w, 100) + sozlu * Rational(100 - w, 100)"]),
    "harita": (["Ölçeği 1/{olcek} olan bir haritada iki köy arası {cm} cm'dir. Gerçek uzaklık kaç km'dir?"],
               {"olcek": ("t", 10000, 90000), "cm": ("d", 2, 18)}, ["gercek_cm = cm * olcek", "gercek_km = gercek_cm / 100000"]),
    "fark": (["Birinci kabloda {a} m, ikinci kabloda {b} m tel vardır. Uzun kablo kısa kablodan kaç metre uzundur?"],
             {"a": ("d", 20, 90), "b": ("d", 20, 90)}, ["fark = abs(a - b)"]),
    "oran_bol": (["{toplam} TL, {a} ve {b} sayılarıyla doğru orantılı olarak iki kardeşe paylaştırılıyor. Büyük payı alan kardeş kaç TL alır?"],
                 {"toplam": ("i", 200, 900), "a": ("d", 1, 6), "b": ("d", 1, 6)}, ["pay_a = toplam * a / (a + b)", "pay_b = toplam * b / (a + b)", "sonuc = max(pay_a, pay_b)"]),
    # --- binlik ayırıcı
    "bilet": (["Bir stadyumda {kapasite} koltuk vardır. Maça {gelen} kişi geldiğine göre kaç koltuk boş kalmıştır?"],
              {"kapasite": ("t", 40000, 80000), "gelen": ("t", 10000, 39000)}, ["bos = kapasite - gelen"]),
    "fabrika": (["Bir fabrika günde {gunluk} vida üretiyor. {gun} günde üretilen vidalar {kutu} tanelik kutulara konursa kaç kutu dolar?"],
                {"gunluk": ("t", 10000, 30000), "gun": ("i", 3, 9), "kutu": ("i", 20, 90)}, ["toplam = gunluk * gun", "dolu_kutu = toplam // kutu"]),
    "taksit": (["Fiyatı {fiyat} TL olan bir bilgisayar için {pesin} TL peşin veriliyor, kalanı {n} eşit taksitle ödeniyor. Bir taksit kaç TL'dir?"],
               {"fiyat": ("t", 20000, 60000), "pesin": ("i", 1000, 9000), "n": ("i", 3, 12)}, ["kalan = fiyat - pesin", "taksit = Rational(kalan, n)"]),
    "secim": (["Bir seçimde {oy} oy kullanılmış, oyların %{oran} kadarı geçersiz sayılmıştır. Geçerli oy sayısı kaçtır? Sonucu tam olarak ver."],
              {"oy": ("t", 20000, 90000), "oran": ("d", 1, 9)}, ["gecersiz = oy * oran / 100", "gecerli = oy - gecersiz"]),
    # --- program yazma alışkanlıkları: doğru modül, sözlük yerine liste, çıktıyı yazdırma
    "secme": (["{n} kişilik bir gruptan {k} kişilik bir ekip kaç farklı şekilde seçilir?"],
              {"n": ("i", 7, 14), "k": ("i", 2, 5)}, ["#from math import comb", "sonuc = comb(n, k)"]),
    "siralama": (["{n} farklı kitap bir rafa yan yana kaç farklı şekilde dizilebilir?"],
                 {"n": ("i", 4, 8)}, ["#from math import factorial", "sonuc = factorial(n)"]),
    "denklem": (["Hangi sayının {k} katının {b} fazlası {c} eder?"],
                {"k": ("i", 3, 9), "b": ("d", 2, 20), "c": ("i", 60, 200)}, ["#from sympy import symbols, solve", "x = symbols('x')", "cozum = solve(k * x + b - c, x)", "sonuc = cozum[0]"]),
    "iki_bilinmeyen": (["Toplamları {t}, farkları {f} olan iki sayıdan büyüğü kaçtır?"],
                       {"t": ("d", 40, 90), "f": ("d", 3, 30)}, ["#from sympy import symbols, solve", "x, y = symbols('x y')", "cozum = solve([x + y - t, x - y - f], [x, y])", "sonuc = cozum[x]"]),
    "bolunen": (["1'den {n}'e kadar olan tam sayılardan kaç tanesi {a} ile bölünür ama {b} ile bölünmez?"],
                {"n": ("i", 80, 400), "a": ("i", 3, 6), "b": ("i", 7, 11)}, ["sonuc = sum(1 for i in range(1, n + 1) if i % a == 0 and i % b != 0)"]),
    "olasilik": (["Bir kutuda {a} beyaz, {b} siyah ve {c} yeşil bilye vardır. Rastgele çekilen bir bilyenin siyah olmama olasılığı kaçtır?"],
                 {"a": ("i", 2, 9), "b": ("i", 2, 9), "c": ("i", 2, 9)}, ["toplam = a + b + c", "olasilik = Rational(a + c, toplam)"]),
    "obeb": (["{a} litre ve {b} litre süt, hiç artmayacak biçimde eşit hacimli en büyük şişelere konacaktır. Bir şişe kaç litre olmalıdır?"],
             {"a": ("i", 24, 180), "b": ("i", 24, 180)}, ["#from math import gcd", "sonuc = gcd(a, b)"]),
    "kesir": (["Bir çiftçi tarlasının {a}/{b} kadarına buğday, {c}/{d} kadarına arpa ekiyor. Tarlanın kaçta kaçı ekilmiştir?"],
              {"a": ("i", 1, 2), "b": ("i", 5, 8), "c": ("i", 1, 2), "d": ("i", 7, 11)}, ["ekili = Rational(a, b) + Rational(c, d)"]),
    "taban": (["{n} sayısının {t} ile bölümünden kalan ile bölümün toplamı kaçtır?"],
              {"n": ("i", 200, 999), "t": ("i", 7, 23)}, ["bolum, kalan = divmod(n, t)", "sonuc = bolum + kalan"]),
    "us": (["Bir bakteri kültüründe her saat sayı {k} katına çıkıyor. Başlangıçta {n} bakteri varsa {s} saat sonra kaç bakteri olur?"],
           {"k": ("i", 2, 4), "n": ("i", 20, 90), "s": ("i", 3, 6)}, ["sonuc = n * k ** s"]),
}


def draw(kind: tuple, rng: random.Random) -> Rational:
    form, low, high = kind
    if form == "i":
        return Rational(rng.randint(low, high))
    if form == "t":
        step = rng.choice([1, 10, 50, 100])
        return Rational(rng.randint(low // step, high // step) * step)
    scale = 10 if form == "d" else 100
    while True:
        n = rng.randint(low * scale + 1, high * scale)
        if n % 10:                      # always shows its decimals
            return Rational(n, scale)


def literal(value: Rational) -> str:
    return str(value.p) if value.q == 1 else f"Rational('{tr_number(value).replace('.', '').replace(',', '.')}')"


def make(name: str, rng: random.Random) -> Item:
    texts, numbers, lines = T[name]
    values = {key: draw(kind, rng) for key, kind in numbers.items()}
    text = rng.choice(texts).format(**{k: tr_number(v) for k, v in values.items()})
    imports = [line[1:] for line in lines if line.startswith("#from")]
    body = [line for line in lines if not line.startswith("#from")]
    assigned = [f"{key} = {literal(value)}" for key, value in values.items()]
    if "Rational(" in "\n".join(assigned + body):
        merged = next((i for i in imports if i.startswith("from sympy import")), None)
        if merged:
            imports[imports.index(merged)] = merged + ", Rational"
        else:
            imports.insert(0, "from sympy import Rational")
    result = body[-1].split("=")[0].strip()
    program = "\n".join(imports + ([""] if imports else []) + assigned + [""] + body + [f"print({result})"])
    return Item(name, text, program)
