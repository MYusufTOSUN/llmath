# LLMath

Türkçe matematik sorularını iki ayrı yoldan çözen, cevabını kendi denetleyen ve ne kadar güvenilir olduğunu söyleyen bir uygulama. Aynı depoda, altı dil modelini doğruluk ve hata türü bakımından karşılaştıran deneyler de bulunur.

## Nasıl çalışır?

1. **Sayı koruması.** Türkçede ondalık ayırıcı virgüldür. Modeller program yazarken `8,4` sayısını kolayca `8` ve `4` diye böler. Uygulama sorudaki sayıları önceden hazırlar, programda yine de bölünen sayı varsa onarır.
2. **İki yöntem.** Model soruyu bir kez adım adım çözer, bir kez de Python programı yazar. Program yalıtılmış bir süreçte çalışır.
3. **Karşılaştırma.** İki sonuç aynıysa cevap "Güvenilir" etiketini alır. Farklıysa model soruyu bir kez de derin düşünerek çözer. Sonuçlar yine uyuşmazsa cevap "Şüpheli" olarak gösterilir.
4. **Hesap denetimi.** Çözümde yazılan eşitlikler SymPy ile yeniden hesaplanır.

Etiket, yöntemlerin ne kadar uyuştuğunu gösterir. Cevabın kesin doğru olduğu anlamına gelmez.

## Kurulum

Python 3.12 ya da 3.13 gerekir. Windows'ta yoksa: `winget install --id Python.Python.3.12 --scope user`

| | Windows | macOS ve Linux |
| --- | --- | --- |
| İndirme | `git clone https://github.com/MYusufTOSUN/llmath.git` | aynı |
| Kurulum | `.\kur.bat` | `sh kur.sh` |
| Başlatma | `.\baslat.bat` | `sh baslat.sh` |
| Durdurma | "LLMath" penceresini kapatın | `Ctrl+C` |

Komutlar proje klasöründe çalıştırılır (`cd llmath`). Git yoksa GitHub sayfasındaki **Code → Download ZIP** ile indirip klasöre çıkarın. Windows'ta `kur.bat` ve `baslat.bat` dosyalarına çift tıklamak da yeterlidir. Windows "bilinmeyen yayımcı" uyarısı verirse **Ek bilgi → Yine de çalıştır** deyin.

Uygulama http://127.0.0.1:8000 adresinde açılır. Kurulumdan sonra internet gerekmez.

- **Gömülü model:** Türkçe matematik için eğittiğimiz LLMath 4B kurulumla birlikte iner (2,5 GB). En az 8 GB bellek önerilir. İndirme kesilirse kurulumu yeniden çalıştırın, kaldığı yerden sürer.
- **Ekran kartı olmayan bilgisayar:** Çalışır, ama iki yöntem uyuşmadığında başlayan derin düşünme birkaç dakika sürebilir. Çöz sayfasındaki **Derin düşünme** düğmesiyle kapatılabilir.
- **Modelsiz kurulum:** `.\kur.bat modelsiz` ya da `sh kur.sh modelsiz`. Kayıtlı çözümler, sonuçlar, alıştırma ve satır denetimi modelsiz de çalışır.
- **Qwen3 8B ile (Windows):** `.\kur.bat arastirma`. Ollama ve yaklaşık 8 GB ekran kartı belleği gerekir.
- **Telefondan (Windows):** `.\baslat.bat telefon`. Aynı Wi-Fi ağındaki telefon, ekrandaki QR kodla bağlanır.

Kurulum, temiz macOS, Windows ve Linux makinelerinde her değişiklikten sonra kendiliğinden denenir ([kurulum.yml](.github/workflows/kurulum.yml)). Intel işlemcili Mac'lerde canlı çözüm çalışmaz; uygulama kayıtlı çözümlerle açılır.

## Sayfalar

| Sayfa | İçerik |
| --- | --- |
| Çöz | Sorunun aşama aşama canlı çözümü |
| Çözümümü denetle | Öğrencinin yazdığı çözümdeki ilk hatalı satır |
| Virgül tuzağı | Aynı sorunun sayı koruması kapalı ve açıkken yazılan programları |
| Sonuçlar | Modellerin doğruluğu, Türkçe ve İngilizce farkı, hata türleri |
| Karşılaştır | Aynı soruya bütün modellerin verdiği cevaplar |
| Alıştır | Cevabı SymPy ile hesaplanan yeni sorular |

## Sonuçlar

Uygulamanın akışı, Qwen3 8B ile 300 Türkçe soruda:

| | Doğru |
| --- | --- |
| Tek yöntem (adım adım) | 268/300 (%89,3) |
| LLMath | 288/300 (%96,0) |
| "Güvenilir" dediği cevaplar | 275/280 (%98,2) |
| "Şüpheli" dediği cevaplar | 13/20 (%65,0) |

LLMath tek yöntemin 23 yanlışını düzeltti, 3 doğrusunu bozdu (McNemar, p < 0,001).

Kazanç üç model boyunda da görülüyor (eğitilmemiş modeller, aynı 300 soru):

| | Tek yöntem | LLMath |
| --- | --- | --- |
| Qwen3 1.7B | 187 (%62,3) | 235 (%78,3) |
| Qwen3 4B | 262 (%87,3) | 282 (%94,0) |
| Qwen3 8B | 268 (%89,3) | 288 (%96,0) |

Gömülü model, Qwen3 4B'nin bu projede eğitilmiş hâlidir. 4B bir kez de zor MATH soruları eklenerek eğitildi:

| Doğru sayısı | Eğitimden önce | Gömülü model | Zor sorularla |
| --- | --- | --- | --- |
| 300 Türkçe soru, bütün akış | 282 | 284 | 283 |
| Ondalık sayılı 85 soru, bütün akış | 82 | 85 | 84 |
| Ondalık sayılı 85 soru, yalnız adım adım | 65 | 78 | 68 |
| Sayıyı virgülden bölen program (85 soruda) | 23 | 0 | 0 |

Eğitim, ondalık sayıyı bölme hatasını sıfırladı; bütün akışın doğruluğunu belirgin biçimde değiştirmedi. 1.7B'de de sonuç aynıdır, bu yüzden 8B eğitilmedi.

Modellerin karşılaştırması, 300 Türkçe ve 200 İngilizce soruda:

| Model | Adım adım | Program |
| --- | --- | --- |
| Gemini 3.5 Flash-Lite | %97,0 | %91,6 |
| Qwen3 8B, düşünerek | %95,4 | %90,2 |
| Qwen3 8B | %90,0 | %78,0 |
| Phi-4-mini-reasoning 3.8B | %80,2 | — |
| DeepSeek-R1 8B | %78,6 * | — |
| Llama 3.1 8B | %52,0 | %52,4 |

\* DeepSeek-R1, Türkçe MATH soruları dışında kalan 420 soruda ölçüldü.

Veri setleri, deney komutları, istatistikler ve hata türleri [ARASTIRMA.md](ARASTIRMA.md) dosyasındadır.

## Klasörler

```
llmath/     çözüm akışı, sayı koruması, doğrulama, yalıtılmış çalıştırma, gömülü model, deney araçları
api/        FastAPI servisi
web/        uygulama arayüzü ve kayıtlı veriler
training/   eğitim verisi üretimi ve QLoRA eğitimi
scripts/    veri seti üretimi, ölçüm ve raporlar
ui/         etiketleme için kullanılan Streamlit ekranı
data/       soru setleri (JSONL)
tests/      testler: python -m pytest
```

## Güvenlik

Modelin yazdığı program ayrı bir Python sürecinde, süre sınırıyla çalışır. Yalnız `math`, `fractions` ve `sympy` gibi hesaplama modüllerine izin verilir; dosya, ağ ve API anahtarlarına erişemez. Bu koruma kişisel kullanım içindir, uygulama herkese açık bir sunucu olarak tasarlanmadı.

## Lisans

Kod MIT lisanslıdır ([LICENSE](LICENSE)). Veri setlerinin lisansları ARASTIRMA.md dosyasındaki tablolardadır.
