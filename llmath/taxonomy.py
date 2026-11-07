"""Error taxonomy and annotation codebook (j0.6): a stage adapted from Newman + an error type for every wrong answer.

E1–E9 come from Li et al. (2024); E10–E12 are new in this project. Up to j0.5 the codes were H1–H13; on
2026-11-07 they were renamed E1–E12 so that they cannot be confused with the hypotheses (H1, H2, H4) of the
research proposal, and the codebook changed in three ways:
- E10 (was H10, "Türkçe ifadeyi yanlış yorumlama") covers misreading a linguistic or numeric notation in
  both languages, with three subtypes (E10a number notation, E10b quantity and comparison phrases, E10c other
  words, suffixes and patterns) and a separate flag for local notations such as the Turkish decimal comma.
- H13 ("yarım kalan çıktı") is no longer an error type. Every answer has a run status computed from the
  stored finish reason and program error (tamamlandi, token_siniri, zaman_asimi); in a cut-off output the
  visible error before the cut is labelled, and when there is none the type and the stage are
  "belirlenemedi".
- Both the type and the stage may be "belirlenemedi".
The stages and types classify the error that can be observed in the solution output; they make no claim
about the model's internal process. Labels up to j0.5 stay in the database as they were stored and are read
in the current codes through read_label() (H1–H12 -> E1–E12, H13 -> belirlenemedi).

Y1 and Y2 are not model errors: they record verifier mistakes (research question AS4) and faulty questions,
so that neither is counted against a model. Every type has a definition and an example so that people and
the LLM judge label alike. The author reviewed the codebook on 2026-10-21 (judge version j0.3): the E3/E10
boundary, a narrower E11, E5 against E12, unused data under E8 and misunderstanding the question under E6.

Kod kitabını yazdırmak için: python -m llmath.taxonomy
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sandbox import TIMEOUT_MESSAGE

UNDETERMINED = "belirlenemedi"   # allowed as both an error type and a stage

STAGE_NOTE = ("Aşamalar Newman'ın (1977) hata analizi aşamalarından uyarlanmıştır. Çözüm çıktısında gözlenebilen "
              "hatayı sınıflandırır; modelin içsel süreci hakkında bir iddia taşımaz.")

# Stages adapted from Newman (1977): where in the solution output the first error shows.
NEWMAN_STAGES: dict[str, tuple[str, str]] = {
    "okuma": ("Okuma", "Sorudaki sözcük, sayı ya da sembolleri yanlış okumak."),
    "anlama": ("Anlama", "Sorunun ne istediğini ya da veriler arasındaki ilişkiyi yanlış anlamak."),
    "donusturme": ("Dönüştürme", "Doğru anlaşılan problemi uygun işlemlere ya da matematiksel modele çevirememek."),
    "islem": ("İşlem", "Seçilen işlemleri yürütürken hata yapmak."),
    "kodlama": ("Kodlama", "Doğru bulunan sonucu istenen nicelik ve biçimde ifade edememek."),
    UNDETERMINED: ("Belirlenemedi", "Çıktıda hatanın hangi aşamada doğduğunu gösteren bir iz yok; örneğin çıktı "
                                    "görünür bir hata olmadan kesilmiş."),
}


@dataclass(frozen=True)
class ErrorType:
    code: str
    name: str
    stage: str | None   # the usual stage; the annotator may choose another
    source: str         # "Li vd. 2024", "yeni" or "ölçüm"
    definition: str
    example: str


ERROR_TYPES: dict[str, ErrorType] = {t.code: t for t in [
    ErrorType("E1", "Hesaplama hatası", "islem", "Li vd. 2024",
              "Doğru kurulmuş bir işlemin sonucunu yanlış hesaplamak.",
              "48 × 7 = 326 yazmak (doğrusu 336)."),
    ErrorType("E2", "Sayma hatası", "islem", "Li vd. 2024",
              "Nesneleri, durumları ya da olasılıkları eksik veya fazla saymak.",
              "İki zarda toplamı 7 olan durumları 5 tane saymak (doğrusu 6)."),
    ErrorType("E3", "Bağlam değeri hatası", "okuma", "Li vd. 2024",
              "Sorudaki bir sayıyı yanlış aktarmak ya da başka bir nicelikle karıştırmak. Sayının yazımından "
              "(ondalık ya da binlik ayırıcı, kesir ya da yüzde yazımı) doğan yanlış okumalar E3 değil E10'dur.",
              "Soruda 35 TL olan fiyatı çözümde 53 TL almak; öğrenci sayısı yerine sınıf sayısını kullanmak."),
    ErrorType("E4", "Halüsinasyon", "anlama", "Li vd. 2024",
              "Soruda olmayan bir bilgiyi, koşulu ya da sayıyı çözüme katmak.",
              "Soruda indirim yokken fiyata %10 indirim uygulamak."),
    ErrorType("E5", "Birim dönüşümü hatası", "donusturme", "Li vd. 2024",
              "Çözüm sırasında birimler arasında yanlış dönüşüm yapmak ya da gereken dönüşümü atlamak. Son "
              "cevabın istenen birimde verilmemesi E12'dir.",
              "90 dakikayı 1,3 saat almak; metre ile santimetreyi çevirmeden toplamak."),
    ErrorType("E6", "İşlem (operatör) hatası", "donusturme", "Li vd. 2024",
              "Gereken işlem yerine başka bir işlem seçmek. Sorulanı yanlış anlayıp başka bir nicelik "
              "hesaplamak da (belirli bir ifadenin yanlış yorumlanmasından doğmayan yanlış anlama) E6'dır.",
              "\"3 katından 5 eksik\" ifadesinde 5 eklemek; toplam sorulurken fark hesaplamak."),
    ErrorType("E7", "Formül karışıklığı", "donusturme", "Li vd. 2024",
              "Yanlış formül ya da kural kullanmak.",
              "Dairenin alanı için 2πr kullanmak; sıralı seçimde kombinasyon kullanmak."),
    ErrorType("E8", "Eksik adım", "donusturme", "Li vd. 2024",
              "Çözüm için gerekli bir adımı ya da koşulu atlamak. Sorudaki bir veriyi hiç kullanmamak da E8'dir.",
              "Logaritmalı denklemde tanım kümesini kontrol etmeyip geçersiz kökü de cevaba katmak; soruda "
              "verilen \"6 öğrenci tenis oynuyor\" bilgisini hiç kullanmamak."),
    ErrorType("E9", "Çelişkili adım", "islem", "Li vd. 2024",
              "Önceki adımlarla ya da kendi içinde çelişen bir adım atmak.",
              "Bir adımda x = 4 bulup sonraki adımda x = 6 ile devam etmek."),
    ErrorType("E10", "Dilsel veya sayısal gösterimi yanlış yorumlama", "okuma", "yeni",
              "Sorudaki bir sayı gösterimini, bir nicelik ya da karşılaştırma ifadesini veya bir sözcüğü, eki ya "
              "da kalıbı yanlış yorumlamak. Türkçe ve İngilizce sorulara aynı tanımla uygulanır ve bir alt tür "
              "seçilir (E10a, E10b, E10c). Hata, bir dilin yerel sayı yazımından doğduysa (Türkçede ondalık "
              "virgül ve binlik nokta, İngilizcede binlik virgül) ayrıca \"yerel\" işaretlenir. Sayı gösterimi "
              "hataları okuma, sözcük ve kalıp hataları çoğunlukla anlama aşamasındadır.",
              "Türkçe: \"6,5\" ondalık sayısını 6 ve 5 diye iki sayı okumak, PoT'de Rational(6, 5) yazmak (E10a, "
              "yerel). İngilizce: \"12,450\" sayısını 12 ve 450 diye iki sayı okumak (E10a, yerel). \"en az\" ile "
              "\"en çok\"u ya da \"at least\" ile \"at most\"u karıştırmak (E10b)."),
    ErrorType("E11", "Kod/araç hatası", "islem", "yeni",
              "PoT kodunun çalışmaması (hata vermesi, cevabı yazdırmaması) ya da kurulan planın koda yanlış "
              "aktarılması (değişken karışıklığı, yanlış fonksiyon kullanımı). Planın kendisi yanlışsa tür E6 "
              "ya da E7'dir.",
              "Tanımlanmamış bir değişken kullanıp NameError almak; sonucu yazdırmayı unutmak; solve() "
              "sonucunu sözlük sanıp indekslemek."),
    ErrorType("E12", "Biçim/kodlama hatası", "kodlama", "yeni",
              "Doğru hesaplanmış bir sonucu son adımda istenen nicelik ya da biçim dışında vermek.",
              "Soru dakikayı sorarken cevabı saat olarak vermek; kesir istenirken yuvarlanmış ondalık vermek."),
    ErrorType("Y1", "Cevap aslında doğru (doğrulayıcı hatası)", None, "ölçüm",
              "Modelin cevabı doğru, doğrulayıcı reddetmiş. Model hatası sayılmaz; doğrulayıcının "
              "yanlış negatif oranını ölçer.",
              "Beklenen 1/2, modelin cevabı \"yarım\"."),
    ErrorType("Y2", "Soru ya da cevap anahtarı hatalı", None, "ölçüm",
              "Soru metni belirsiz ya da hatalı, veya cevap anahtarı yanlış. Model hatası sayılmaz.",
              "Cevap anahtarı 600, doğru cevap 550."),
]}

MEASUREMENT_CODES = frozenset(code for code, t in ERROR_TYPES.items() if t.source == "ölçüm")

# Subtypes: only E10 has them. A label of another type has no subtype and no local-notation flag.
SUBTYPES: dict[str, dict[str, tuple[str, str]]] = {"E10": {
    "E10a": ("Sayı gösterimi", "Ondalık ya da binlik ayırıcı, kesir ve yüzde yazımı."),
    "E10b": ("Nicelik ve karşılaştırma ifadesi", "\"en az\"/\"en çok\", \"at least\"/\"at most\", \"-den fazla\" gibi."),
    "E10c": ("Öteki sözcük, ek ve kalıplar", "Bir sözcüğün, ekin ya da kalıbın anlamını yanlış okumak; ör. "
             "\"yarısı kadar\"ı \"yarısından fazla\" okumak."),
}}

# Computed for every answer from what was stored, never chosen by an annotator.
RUN_STATUSES: dict[str, str] = {
    "tamamlandi": "Çıktı tamamlandı",
    "token_siniri": "Çıktı token sınırında kesildi",
    "zaman_asimi": "Program zaman aşımına uğradı",
}

# Codes up to j0.5 and how they read in j0.6. H13 was a cut-off output, which is now the run status;
# its type and stage are undetermined.
LEGACY_CODES: dict[str, str] = {f"H{i}": f"E{i}" for i in range(1, 13)} | {"H13": UNDETERMINED}


def run_status(finish_reason: str | None, exec_error: str | None) -> str:
    """tamamlandi, token_siniri (the model's output was cut at the token limit) or zaman_asimi (the PoT
    program ran out of time)."""
    if finish_reason == "length":
        return "token_siniri"
    if exec_error == TIMEOUT_MESSAGE:
        return "zaman_asimi"
    return "tamamlandi"


@dataclass(frozen=True)
class Label:
    error_type: str | None
    error_subtype: str | None
    local_notation: bool | None
    stage: str | None


def read_label(error_type: str | None, stage: str | None, error_subtype: str | None = None,
               local_notation: bool | None = None) -> Label:
    """A stored label in the current codes, for analyses that mix labels of different codebook versions.

    H1–H12 (up to j0.5) become E1–E12; an old H10 has no subtype. H13 becomes "belirlenemedi" for both the
    type and the stage: the cut-off itself is the run status. Current codes are returned unchanged.
    """
    if error_type in LEGACY_CODES:
        code = LEGACY_CODES[error_type]
        return Label(code, None, None, UNDETERMINED if error_type == "H13" else stage)
    return Label(error_type, error_subtype, local_notation, stage)


def solution_steps(solution: str) -> list[str]:
    """The numbered steps a CoT label refers to: paragraphs, or lines when there is a single paragraph.

    A displayed formula (\\[ ... \\] or $$ ... $$) that contains a blank line stays in one step, so it
    is never cut in two. The labelling page and the LLM judge both number steps with this, so their
    step numbers agree.
    """
    parts = [p.strip() for p in re.split(r"\n\s*\n", solution) if p.strip()]
    if len(parts) <= 1:
        return [line for line in solution.splitlines() if line.strip()]
    steps, current = [], ""
    for part in parts:
        current = f"{current}\n\n{part}" if current else part
        if current.count("\\[") <= current.count("\\]") and current.count("$$") % 2 == 0:
            steps.append(current)
            current = ""
    return steps + ([current] if current else [])


def codebook_markdown() -> str:
    lines = ["# Hata etiketleme kod kitabı (j0.6)", "", "## Newman'dan uyarlanmış aşamalar", "", STAGE_NOTE, "",
             "| Aşama | Tanım |", "| --- | --- |"]
    lines += [f"| {name} | {definition} |" for name, definition in NEWMAN_STAGES.values()]
    lines += ["", "## Hata türleri", "", "| Kod | Tür | Olağan aşama | Kaynak | Tanım | Örnek |",
              "| --- | --- | --- | --- | --- | --- |"]
    for t in ERROR_TYPES.values():
        stage = NEWMAN_STAGES[t.stage][0] if t.stage else "—"
        lines.append(f"| {t.code} | {t.name} | {stage} | {t.source} | {t.definition} | {t.example} |")
    lines += ["", f"Hata türü de aşama da \"{UNDETERMINED}\" olabilir: çıktıda görünür bir hata yoksa (ör. çıktı "
              "hatasız biçimde kesilmişse) ya da hata sınıflandırılamıyorsa.",
              "", "## E10 alt türleri", "", "| Alt tür | Ad | Tanım |", "| --- | --- | --- |"]
    lines += [f"| {code} | {name} | {definition} |" for code, (name, definition) in SUBTYPES["E10"].items()]
    lines += ["", "E10 etiketinde ayrıca \"yerel\" (evet/hayır) işaretlenir: hata bir dilin yerel sayı yazımından "
              "(ondalık ya da binlik ayırıcı) doğduysa evet.",
              "", "## Çalıştırma durumu (otomatik)", "",
              "Hata türü değildir; saklanan bitiş nedeninden ve program hatasından hesaplanır. Kesilmiş bir "
              "çıktıda kesilmeden önce görünür bir hata varsa o etiketlenir, yoksa tür ve aşama "
              f"\"{UNDETERMINED}\" olur.", "", "| Durum | Anlam |", "| --- | --- |"]
    lines += [f"| {key} | {meaning} |" for key, meaning in RUN_STATUSES.items()]
    lines += ["", "## j0.5'e kadarki kodlar", "", "Eski etiketler silinmez; analizlerde şöyle okunur:", "",
              "| Eski kod | j0.6 |", "| --- | --- |"]
    lines += [f"| {old} | {new}" + (" (kesilmenin kendisi artık çalıştırma durumu)" if old == "H13" else "") + " |"
              for old, new in LEGACY_CODES.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(codebook_markdown(), end="")
