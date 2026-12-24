# LLMath: araştırma kayıtları

Deneylerin yöntemi, komutları ve sonuçları. Uygulamanın tanıtımı ve kurulumu [README.md](README.md) dosyasındadır.

Türkçe matematik sorularını farklı büyük dil modelleriyle (LLM) çözen, cevapları cevap anahtarı ve SymPy ile katmanlı olarak doğrulayan ve modelleri doğruluk ile hata türleri açısından karşılaştıran sistem. Bitirme projesi, **pilot sürüm (v0.1)**.

Akış: soru → LLM çözümü (adım adım ya da SymPy kodu) → cevap çıkarımı → Türkçe biçim normalleştirme → doğrulama → veritabanı → pano.

## Deney araçlarının kurulumu (Windows, PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .

# Yerel model (Ollama kurulu olmalı: https://ollama.com)
ollama pull qwen3:8b

# İsteğe bağlı: Gemini için ücretsiz anahtar (https://aistudio.google.com/apikey)
Copy-Item .env.example .env   # sonra .env içine GEMINI_API_KEY yazın
```

Aşağıdaki komutlar proje klasöründe, sanal ortamın Python'u ile çalıştırılır (`.\.venv\Scripts\python.exe` ya da ortam etkinse `python`).

| İş | Komut |
| --- | --- |
| Toplu deney (pilot) | `python -m llmath.runner --name pilot-1 --models qwen3-8b --strategies cot pot` |
| Ana deney (500 soru) | `python -m llmath.runner --name main-1 --data data/main_v1.jsonl --models qwen3-8b` (modeller ayrı süreçlerde aynı anda çalışabilir) |
| Yarıda kalan deneye devam | aynı komutu aynı `--name` ile tekrar çalıştırın; bir model art arda 5 API hatası alırsa (ör. günlük kota) durur |
| API + arayüz | `baslat.bat` dosyasına çift tıklayın (ya da `.\baslat.ps1`) → arayüz http://localhost:8501, API belgeleri http://127.0.0.1:8000/docs. `baslat.bat` gerekirse Ollama'yı da açar, ikisi zaten çalışıyorsa yalnız tarayıcıyı açar |
| Bir çalıştırmanın Markdown raporu | `python scripts/report.py --name main-1 --cascade qwen3-8b gemini-flash-lite --out outputs/main-1.md` |
| Kademeli çözüm analizi (AS2) | `python -m llmath.cascade --run pilot-1 --cheap qwen3-8b --strong gemini-flash-lite` |
| Geri bildirimle düzeltme | `python -m llmath.refine --base main-1 --models gemini-flash-lite` (sonuçlar `main-1-refine` adıyla saklanır) |
| LLM-hakem ön etiketleri | `python -m llmath.judge --run main-1 --judge gemini-flash --models qwen3-8b`; insan etiketleriyle uyum için `--agreement` |
| Testler | `python -m pytest` |
| Hata etiketleme kod kitabı | `python -m llmath.taxonomy` |
| Bir çalıştırmayı güncel sandbox ve doğrulayıcıyla yeniden değerlendir | `python scripts/reverify.py --name main-1` (model yeniden çağrılmaz; değişenler `outputs/reverify-main-1-<zaman>.csv`). `--report` veritabanına yazmaz, yalnız fark raporu üretir |
| Sayı yazımı deneyi | `python -m llmath.runner --name numfmt-1 --data data/number_format_v1.jsonl --models gemini-flash-lite`; PoT istem varyantları ayrı bir `--name` ile: `--strategies pot --prompt-variant norational` ya da `--strategies pot --langs tr --prompt-variant trnote` |
| Pilot veri setini yeniden üret | `python scripts/build_pilot_set.py` |
| Ana veri setini yeniden üret | `python scripts/build_main_set.py` (inceleme listesi: `outputs/main_v1_review.md`) |
| Sayı yazımı setini yeniden üret | `python scripts/build_number_format_set.py` |
| Türkçe çeviri v2: denetim ve yeni sürüm | `python scripts/build_main_v2.py --check` (sayı ve formül denetimi); her çeviri için karar verilince `python scripts/build_main_v2.py` → `data/main_v2.jsonl` |
| main-2: değişmeyen cevapları kopyala | `python scripts/copy_answers.py --source main-1 --target main-2 --data data/main_v2.jsonl` (İngilizce, şablon ve metni birebir aynı kalan sorular; tekrar çalıştırmak güvenli) |
| main-2: yeni Türkçeyi çöz | `python -m llmath.runner --name main-2 --data data/main_v2.jsonl --models <model> --subsets P1 P2 --langs tr` |
| main-2: kapsam denetimi | `python scripts/check_coverage.py --name main-2 --data data/main_v2.jsonl` (eksik, eski çeviriyle ya da sonradan düzeltilmiş metinle verilmiş cevap varsa hata verir; `--drop-stale` sonradan düzeltilen sorulara verilmiş cevapları siler) |

Kullanılabilir model anahtarları `llmath/config.py` içindeki `MODELS` sözlüğündedir: `qwen3-8b`, `qwen3-8b-think`, `llama3.1-8b`, `deepseek-r1-8b`, `phi4-mini-reasoning`, `gemini-flash-lite`, `gemini-flash`. Ollama modelleri indirilmişse, bulut modelleri ise `.env` içinde anahtarı varsa kullanılabilir.

## Pilot veri seti (`data/pilot.jsonl`, 40 öğe)

| Alt küme | İçerik | Kaynak ve lisans |
| --- | --- | --- |
| P1 | 10 ilköğretim sözel problemi (Türkçe) | [GSM8K-TR](https://huggingface.co/datasets/bezir/gsm8k-tr), MIT |
| P2 | 10 MATH-500 problemi, Türkçe + İngilizce paralel | [MCLM MT-MATH100](https://huggingface.co/datasets/amphora/MCLM), MIT |
| P3 | 10 taze Türkçe şablon sorusu (LGS/YKS tarzı); cevaplar SymPy ile hesaplanır | Bu proje, CC BY 4.0 |

Makine çevirileri elle gözden geçirildi; düzeltmeler gerekçeleriyle birlikte `scripts/build_pilot_set.py` içinde (`CORRECTIONS`, `EXCLUDE`) ve her sorunun `note` alanında kayıtlıdır. Örnek: GSM8K-TR'deki bir sorunun cevap anahtarı hatalıydı (600 yerine 550).

## Ana veri seti (`data/main_v1.jsonl`, 500 öğe)

| Alt küme | İçerik | Kaynak ve lisans |
| --- | --- | --- |
| P1 | 120 GSM8K test problemi, Türkçe + İngilizce paralel (240 öğe) | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) ve GSM8K-TR, MIT |
| P2 | 80 MATH-500 problemi, Türkçe + İngilizce paralel (160 öğe); konu ve zorluk düzeyi MATH-500'den | MCLM MT-MATH100, MIT |
| P3 | 100 taze Türkçe şablon sorusu (20 şablon × 5) | Bu proje, CC BY 4.0 |

Pilotta kullanılan sorular ana sete alınmadı. GSM8K-TR yerelleştirilmiş bir çeviridir: bazı sorularda sayılar değişmiş, bazılarında cevap anahtarı hatalı. Bu yüzden P1'e yalnızca Türkçe çevirisi dosyada beklenen sırada duran ve sayıları ile cevabı İngilizce aslıyla birebir eşleşen sorular alındı (1319 test sorusundan 622'si); cevap anahtarı İngilizce asıldan gelir. Sıra koşulu gereklidir, çünkü az sayılı sorularda başka bir problem rastlantıyla aynı sayıları ve aynı cevabı taşıyabiliyor (19 böyle eşleşme vardı). P1'in Türkçe metinlerinde ondalık ayırıcı virgül, binlik ayırıcı noktadır (2,74; 1.250). P2 metinleri LaTeX olduğu için formüllerdeki sayılar kaynaktaki gibi bırakıldı.

Otomatik kontrollerin işaretlediği 24 öğe incelendi, ardından 200 Türkçe metnin tamamı İngilizce aslıyla yan yana okundu. 14 Türkçe metin düzeltildi. Bunlardan anlamı değiştirenler şunlardı: "segments" kelimesinin "doğrular" diye çevrilmesi, "per meter" ifadesinin "metrekare" diye çevrilmesi, çeviride düşen "en az" ve "her biri", ayrıca üç soruda kaybolan şekil. İngilizce aslı belirsiz olan bir soru çıkarıldı. Kararlar `scripts/build_main_set.py` içinde (`CORRECTIONS`, `CHECKED`, `EXCLUDE`), özetleri `outputs/main_v1_review.md` dosyasındadır.

## Türkçe çeviri v2 (`data/tr_v2/`)

Ana setin Türkçe metinleri hazır makine çevirileriydi:
- GSM8K-TR, veri kartına göre insan katkısı ve Gemini 1.5 Flash/Pro ile çevrilip yerelleştirilmiş (Bezir, 2024).
- MCLM MT-MATH100, GPT-4o ile çevrilmiş ve yayımcıları bir insan kontrolünden söz etmiyor.

Yazar 22 Ekim 2026'da bu çevirileri yetersiz buldu. Bunun üzerine 200 sorunun hepsi (120 GSM8K, 80 MATH) İngilizce asıllarından tek tek yeniden çevrildi (Claude). Çeviri kuralları:
- **Yerelleştirme yok:** İsimler, para birimi ve birimler aslındaki gibi kalır; yalnızca dil değişir.
- **Sayılar Türkçe yazımla:** 2,74; 88.000.
- **Formüller ve şekiller:** Kaynaktakiyle birebir aynıdır.

Bir İngilizce adın Türkçe bir sözcükle karışması gibi zorunlu küçük açıklamalar, çeviri dosyasında not olarak kayıtlıdır. "Anne" adı buna örnektir; yazar incelemede bu adı "Max" yaptı.

`python scripts/build_main_v2.py --check`, her çevirinin sayılarını (GSM8K) ve formüllerini (MATH) İngilizce asılla karşılaştırır.

Yazar çevirileri arayüzün **Çeviri inceleme** sayfasında İngilizceyle yan yana okur. Kararları `data/tr_v2/inceleme.jsonl` dosyasına yazılır ve düzeltmeleri yeni veri sürümüne (`data/main_v2.jsonl`) uygulanır. Yeni Türkçe sorular `<çift>-tr2` kimliğini alır.

**İlk tur (22 Ekim 2026, sonradan geçersiz sayıldı):**
- **Okunan 45 çeviri:** Yazar ilk 45 GSM8K çevirisini okudu ve anlamı bozan bir hata bulmadı. İki küçük düzeltme yaptı: "Anne" adı "Max" oldu, "5:6" oranı "5/6" diye yazıldı.
- **Okunmadan onaylanan 155 çeviri:** Kalan 75 GSM8K ve 80 MATH çevirisi okunmadan onaylandı (`toplu_onay` kararı).
- **m-p1-0163:** İngilizce aslı belirsiz olan bu soru onaylandı. Çevirisi cevap anahtarının okumasını izler.

Sonradan ilk turda tarayıcının otomatik çevirisinin açık olduğu anlaşıldı. Bu çeviri sayfanın iki sütununu da değiştiriyordu: İngilizce asıl Türkçe makine çevirisine dönmüş, Türkçe metinde de sözcükler değişmişti. Yazar bu yüzden 23 Ekim 2026'da 200 çevirinin hepsini sıfırdan, tarayıcı çevirisi kapalıyken yeniden incelemeye başladı.

**İkinci tur (23 Ekim 2026, geçerli):** Yazar 200 çevirinin hepsini okudu. 194'ünü olduğu gibi onayladı, 6'sını düzeltti. Yaptığı iki düzeltme Claude'un uyarısı üzerine geri alındı:
- **m-p2-057:** "nearest tenth of a cent" için yazılan "en yakın onluğa", sorunun cevabını değiştiriyordu (cevap anahtarı 5.4). Çeviri eski hâline döndü.
- **m-p2-010:** Çıkarılan "zihinden" (in your head) geri kondu.

Kalan 6 düzeltmenin üçü İngilizceden bilerek ayrılıyor:
- **m-p1-0254 ve m-p1-0536:** "Anne" adı, Türkçedeki "anne" sözcüğüyle karışmasın diye "Max" ve "Ann" oldu.
- **m-p1-0608:** "Assuming that sales tax is included" cümlesi yazarın kararıyla çevrilmedi. Cevap değişmiyor.

Öteki üç düzeltme yalnızca söyleyişi değiştiriyor:
- **m-p1-0391:** 5:6 oranı 5/6 diye yazıldı.
- **m-p1-0490:** "söz verirse" kaldırıldı.
- **m-p1-0997:** "son durumda" eklendi; bu, cevap anahtarındaki okumayı açık hâle getiriyor.

Gemini'nin metni değişen 4 soruya daha önce verdiği cevaplar silindi ve yeni metinle yeniden soruldu (`check_coverage.py --drop-stale`).

İlk turun kararları `data/tr_v2/inceleme_tur1.jsonl` dosyasında saklanır. Geçerli olan yalnızca `inceleme.jsonl` dosyasındaki kararlardır. İlk turda düzeltilen iki soruda sayfa eski düzeltmeyi not olarak gösterir; yazar düzeltmeyi yeniden yapıp yapmamaya karar verir. `main_v2.jsonl` dosyasının kaynak alanı, her sorunun okunup onaylandığını, okunup düzeltildiğini ya da okunmadan onaylandığını söyler.

Eski Türkçe sonuçlar "makine çevirisi" koşulu olarak saklanır ve bütün modeller yeni Türkçe metinlerle yeniden koşulur. Böylece çeviri kalitesinin Türkçe–İngilizce farkına etkisi ayrıca ölçülebilir.

Yeni sonuçlar `main-2` çalıştırmasındadır. Eski çeviriyle anlamca aynı olan sorular da yeniden çözülür, çünkü modeller anlamı değil metni okur. Yalnızca m-p2-069'un metni eski çeviriyle birebir aynıdır; onun main-1 cevapları kopyalandı. İngilizce ve şablon sorularının cevapları da main-1'den kopyalanır, çünkü bu metinler iki sürümde aynıdır.

Bilinen bir yanlılık riski var: kısmen Gemini ile üretilmiş GSM8K-TR Gemini'yi kayırabileceği gibi, Claude çevirisi de ileride test edilecek Claude modellerini kayırabilir.

## Doğrulama katmanları (`llmath/verify.py`)

1. **Çıkarım:** son `\boxed{}`, "Cevap:" satırı ya da son sayı (PoT'de programın son çıktı satırı).
2. **Türkçe normalleştirme** (`llmath/normalize.py`): ondalık virgül (`3,5`), binlik nokta (`1.250`), `%25`, para birimleri (`\$221`, `₺300`), birimler ve ekler (`25 TL'dir`, `15 kasa`, `864 \text{ in}^2`), `x = 4`, `x = 2 veya x = -3`. Sayıdan sonra gelen kelime değişken ya da fonksiyon olabiliyorsa (`2 x`, `3 pi`) silinmez.
3. **Belirsiz yazımın okunması:** `1.250` hem 1250 hem 1,25 olabilir. Hangisinin geçerli olduğu, cevap anahtarına bakılmadan seçilir:
   - Çözümde belirsiz olmayan bir sayı varsa onun yazımı geçerlidir (`3,5` Türkçe, `3.5` İngilizce yazım) → `cozum_kaniti`.
   - Çözümde böyle bir sayı yoksa ya da iki yazım birden varsa sorunun dili geçerlidir → `soru_dili`.
   - `%25` gibi bir cevap, soru yüzde soruyorsa 25, oran ya da olasılık soruyorsa 25/100 okunur → `soru_ifadesi`.

   Seçen kural ve öteki okumanın kararı değiştirip değiştirmeyeceği her cevapta saklanır.
4. **Metin eşitliği → sayısal eşitlik → Math-Verify → SymPy** (sabitlerde sayısal, değişkenli ifadelerde rastgele nokta testi).

Her kararın hangi katmanda verildiği veritabanına yazılır; böylece katmanların güvenilirliği insan etiketine göre ölçülebilir.

24 Aralık 2026'ya kadar belirsiz bir yazım iki okumayla da denenir, biri anahtarla eşleşirse cevap doğru sayılırdı. Yeni kural kayıtlı cevaplarda hiçbir kararı değiştirmedi (main-1: 4.200, main-2: 4.920 cevap; `python scripts/reverify.py --name main-2 --report`). main-2'de belirsiz yazımlı 10 cevap var: 5'inde çözümdeki sayılar, 3'ünde sorunun dili, 2'sinde sorunun ifadesi belirleyici oldu. Onunda da öteki okuma kararı değiştirirdi.

## Kademeli çözüm (`llmath/cascade.py`)

Ucuz model soruyu hem CoT hem PoT ile çözer. İki cevap uyuşursa kabul edilir, uyuşmazsa soru güçlü modele gönderilir. Analiz kayıtlı cevaplar üzerinde yapılır, ek API çağrısı gerektirmez; doğruluk (Wilson %95 güven aralığı), güçlü model çağrısı sayısı, maliyet ve süre raporlanır, güçlü modelle fark McNemar testiyle sınanır. Pilotta Qwen3 8B → Gemini Flash-Lite kademesi 40 sorunun 37'sini doğru çözdü (güçlü model tek başına 38/40) ve güçlü modeli 40 yerine 15 kez çağırdı.

## İlk ana deney (main-1)

Ana setin 500 sorusu Qwen3 8B (yerel) ve Gemini 3.5 Flash-Lite (ücretsiz API) ile adım adım (CoT) ve SymPy koduyla (PoT) çözüldü: 2.000 cevap, sıcaklık 0, istem sürümü v0.1. 21–22 Ekim 2026'da Llama 3.1 8B (yerel) aynı protokolle eklendi; toplam 3.000 cevap.

| Model | CoT | PoT |
| --- | --- | --- |
| Gemini 3.5 Flash-Lite | %97,8 (489/500) | %90,8 (454/500) |
| Qwen3 8B | %89,4 (447/500) | %78,8 (394/500) |
| Llama 3.1 8B | %51,2 (256/500) | %51,0 (255/500) |

- **Llama 3.1 8B ve Türkçe:** Türkçe–İngilizce farkı çok büyük ve dört karşılaştırmanın hepsinde anlamlı.
  - CoT'ta GSM8K'da İngilizce %90, Türkçe %62 (−27,5 puan); MATH'te İngilizce %44, Türkçe %14 (−30,0 puan). Şablon sorularında %27.
  - PoT'ta fark GSM8K'da −19,2, MATH'te −18,8 puan (hepsi p ≤ 0,004).
  - Nedenlerden biri şu: Türkçe CoT cevaplarının %38'i, cevap verilmeden 4.096 token sınırında kesiliyor; İngilizcede bu oran %9.

- **Türkçe–İngilizce:** Aynı sorular karşılaştırıldığında Qwen3 8B Türkçede anlamlı biçimde geride kalıyor. CoT'ta fark GSM8K'da −9,2, MATH'te −11,3 puan (McNemar p = 0,003 ve 0,049). Gemini'de CoT için anlamlı fark yok; PoT'ta MATH sorularında fark −11,3 puan (p = 0,022).
- **CoT ve PoT:** CoT, iki modelde de iki dilde de PoT'den anlamlı ölçüde iyi.
- **Kademeli çözüm:** Qwen'in CoT ve PoT cevapları uyuşursa cevap kabul ediliyor, uyuşmazsa soru Gemini'ye gidiyor. Doğruluk %97,4; Gemini tek başına %97,8 (p = 0,754). Gemini 500 yerine 126 kez çağrılıyor.
- **Ondalık virgül:** İki model de PoT'ta Türkçe ondalık virgülü yanlış okuyor ("8,4" → `Rational(8, 4)`). Bu, pilotta görülen hatanın aynısı. Hedefli deney aşağıda.

Ayrıntılı tablolar `python scripts/report.py --name main-1 --cascade qwen3-8b gemini-flash-lite --out outputs/main-1.md` ile üretilir.

## Ana deney, yeni çeviriyle (main-2)

main-2'nin veri dosyası `data/main_v2.jsonl`, Türkçe metinleri yeni çeviriden geliyor. İngilizce ve şablon soruları main-1 ile aynı olduğu için bu soruların cevapları main-1'den kopyalandı. 200 yeni Türkçe soruyu bütün modeller yeniden çözdü (26 Ekim 2026'da bitti). Toplam 4.920 cevap var. Kapsam denetiminde eksik cevap, eski çeviriyle verilmiş cevap ve sonradan değişen metne verilmiş cevap yok. DeepSeek-R1'in Türkçe MATH'i kararla kapsam dışında.

| Model | CoT | PoT |
| --- | --- | --- |
| Gemini 3.5 Flash-Lite | %97,0 (485/500) | %91,6 (458/500) |
| Qwen3 8B, düşünme açık | %95,4 (477/500) | %90,2 (451/500) |
| Qwen3 8B | %90,0 (450/500) | %78,0 (390/500) |
| Phi-4-mini-reasoning | %80,2 (401/500) | — |
| DeepSeek-R1 8B (Türkçe MATH hariç) | %78,3 (329/420) | — |
| Llama 3.1 8B | %52,0 (260/500) | %50,8 (254/500) |

- **İki çeviri sürümü arasında anlamlı fark bulunmadı.** Eski makine çevirisiyle yeni çeviri aynı sorularda karşılaştırıldı. Gemini, Qwen3 8B ve Llama'nın 12 model–strateji–alt küme karşılaştırmasının hiçbirinde anlamlı fark çıkmadı (en küçük p = 0,077; Gemini PoT MATH'te 62'den 70'e çıktı). Tek tek sorularda cevaplar sık değişiyor: örneğin Llama PoT GSM8K'da 25 soru yalnız eski çeviride, 21 soru yalnız yenide doğru. Ama değişimler birbirini götürüyor. Anlamlı fark bulunmaması çevirinin etkisiz olduğunu kanıtlamaz; eşdeğerlik projede ±4 puanlık sınırla sınanacak.
- **Küçük modellerde Türkçe açığı yeni çeviriyle de sürüyor.** Qwen3 8B'de açık −7,5 ile −11,2 puan arasında; dört karşılaştırmanın üçünde anlamlı. Llama'da −15 ile −28 puan, Phi'de GSM8K'da −25,8 ve MATH'te −16,2 puan. DeepSeek-R1'de GSM8K'da −8,3 puan. Bu farkların hepsi anlamlı.
- **Düşünme modu açığı kapatıyor.** Qwen3 8B düşünme açıkken CoT'ta Türkçe ile İngilizce arasında neredeyse fark yok: GSM8K'da −1,7, MATH'te 0 puan, ikisi de anlamsız. Aynı model düşünme kapalıyken −7,5 ve −10 puan geride. Gemini'de de dört karşılaştırmanın hiçbiri anlamlı değil.

Ayrıntılı tablolar `python scripts/report.py --name main-2 --out outputs/main-2.md` ile, eski ve yeni çevirinin karşılaştırması `python scripts/compare_translations.py` ile üretilir (`outputs/ceviri-karsilastirma.md`). Hata türleri, API modelleri eklendikten sonra tek ana hakemle etiketlenecek (bkz. Hata etiketleme).

## Sayı yazımı deneyi (`data/number_format_v1.jsonl`, 80 öğe)

main-1'de iki model de PoT'ta Türkçe ondalık virgülü yanlış okudu. Bu deney hatanın ne kadar yaygın olduğunu ve istemle ilgisini ölçer. Set 40 Türkçe–İngilizce soru çiftinden oluşur (8 şablon × 5). Bir çiftin iki sorusunda sayılar ve cevap aynıdır, yalnız dil ve sayı yazımı değişir. D1'deki 30 çiftte ondalık sayılar (Türkçe 8,4; İngilizce 8.4), D2'deki 10 çiftte binlik ayırıcılı büyük sayılar (Türkçe 12.450; İngilizce 12,450) vardır. Cevaplar SymPy ile hesaplanır ve en fazla iki ondalık basamaklıdır; böylece kuruşa yuvarlayan bir model yanlış sayılmaz.

PoT istemi üç biçimde denenir:

| Varyant | İstemdeki fark | Sınanan soru |
| --- | --- | --- |
| `base` | Yok (main-1'deki v0.1 istemi) | Hata bu sette de çıkıyor mu? |
| `norational` | "Kesirli sonuçlarda sympy.Rational kullan" cümlesi yok | Hatayı bu ipucu mu tetikliyor? |
| `trnote` | Türkçe sorulara "ondalık ayırıcı virgül, binlik ayırıcı noktadır" notu eklenir | Açık bir uyarı hatayı önlüyor mu? |

`trnote` yalnız Türkçe istemi değiştirdiği için yalnız Türkçe sorularda çalıştırılır. Her varyant ayrı bir çalıştırma adıyla kaydedilir, istem sürümü (`v0.1`, `v0.1-norational`, `v0.1-trnote`) de her cevabın yanında saklanır.

**Gemini 3.5 Flash-Lite (21 Ekim 2026).** Yeni sette 160 cevabın hepsi doğru (CoT 80/80, PoT 80/80); hiçbir programda sayı yazımı yanlış okunmadı. Türkçe not eklenince model sayıları açıkça dönüştürdü (`"15,8".replace(",", ".")`) ve 40 sorunun hepsini doğru çözdü. Rational ipucu kaldırılınca doğruluk 78/80'e indi: model kayan noktaya geçti ve bir soruda `int(43800 * 0.35)` 15330 yerine 15329 verdi.

main-1'deki dört bölünme hatasının dördü de kumaş şablonundan çıktığı için bu kalıp ayrıca sınandı (`data/number_format_kumas_v1.jsonl`, 55 soru). Setin içeriği:
- K0: main-1'in beş kumaş sorusu, aynen.
- K1–K4: aynı kalıpta, kısa (4,2) ya da iki basamaklı (14,2) sayılar; sayılar virgülle ya da "ve" ile sıralanıyor.
- K1'in İngilizcesi kontrol grubu olarak.

45 Türkçe sorunun 3'ünde yanlış okuma görüldü. "7,5" → `Rational(7, 5)` yazıldı; yanlış cevap main-1'dekiyle aynı. "14,8" → `Rational(14, 8)` yazıldı. Bir programda da sayı dönüştürülmeden `Rational('7,5')` diye verildi. İngilizce kontrol grubu 10/10 doğru. Hücreler arasındaki farklar anlamlı değil.

Gemini'de görülen bölünmelerin hepsi Rational ipucunun olduğu istemde çıktı; ipucusuz istemle yazılan 105 programda bölünme yok ama iki kayan nokta hatası var (Fisher p = 0,26). Qwen3 8B'nin sonuçları bu farkın ipucundan kaynaklanmadığını gösterdi.

**Qwen3 8B (yerel, 21 Ekim 2026).**

| Koşul | Türkçe | İngilizce | Türkçe programlarda bölünme |
| --- | --- | --- | --- |
| CoT | 38/40 | 39/40 | — |
| PoT | 25/40 | 33/40 | 5/40 |
| PoT, Rational ipucu yok | 22/40 | 39/40 | 12/40 |
| PoT, Türkçe sayı notu | 15/40 | — | 19/40 |

- **CoT:** Sayı yazımından etkilenmiyor.
- **PoT:** Türkçe soruların 40'ından 25'i, İngilizce karşılıklarının 33'ü doğru (McNemar p = 0,039). İngilizce programların hiçbirinde bölünme yok.
- **Rational ipucu kaldırılınca:** İngilizce 39/40'a çıkıyor, Türkçe 22/40'a iniyor (Türkçe–İngilizce p < 0,001).
- **Türkçe not eklenince:** Durum düzelmiyor, kötüleşiyor (25/40'tan 15/40'a, p = 0,013). Not modeli virgüle odaklıyor ve model `benzin = Rational(8, 3)  # 8,3 litre = 83/10 litre` gibi programlar yazıyor: değeri yorum satırında doğru biliyor ama kodda virgülü argüman ayıracı olarak kopyalıyor.

Kumaş setinde Qwen'in 45 Türkçe programının 20'sinde bölünme var; bu oran yeni setteki 5/40'tan anlamlı biçimde yüksek (Fisher p = 0,002). İngilizce kontrol grubunda bölünme yok. Virgül ile "ve" arasında ve sayı uzunluğunda fark yok. Rational ipucu kaldırılınca Türkçe doğruluk 15/25'ten 4/25'e düşüyor (McNemar p < 0,001), yani Qwen'de ipucu bölünmeyi artırmıyor, azaltıyor.

Özetle:
- **Hata türü:** Türkçe ondalık virgülün PoT'de yanlış okunması (H10) küçük modelde sık ve gerçek bir hata. Temel istemle, kalıba göre Türkçe programların %12'sinde ile %44'ünde görülüyor.
- **Model farkı:** Güçlü modelde seyrek. Temel istemle Türkçe programlarda Gemini 3/85, Qwen 25/85 (Fisher p < 0,001).
- **İstemin etkisi:** Açık bir Türkçe sayı notu küçük modelde işe yaramıyor, ters tepiyor.

Tablolar: `python scripts/number_format_report.py --model qwen3-8b` (Gemini için `--model gemini-flash-lite`).

## Düşünen modeller (ölçüm)

DeepSeek-R1 8B, Phi-4-mini-reasoning ve Qwen3 8B'nin düşünme açık hâli ana setin tamamına geçmeden önce 20 soruluk sabit bir örneklemde ölçülür (`data/main_v1_sample20.jsonl`, `scripts/build_sample_set.py`). Sorular main-1'den alındığı için sonuçlar main-1'le soru soru karşılaştırılabilir.

İlk ölçümde (sıcaklık 0, 8192 token bağlam) Qwen3 iyi çalıştı: CoT'de 20 sorunun 19'u doğru, düşünme kapalıyken 17'siydi. DeepSeek-R1 ile Phi'nin çıktıları ise tekrar döngüsüne girdi; ikisi de PoT'de hiç kod üretemedi (0/20). Bunun iki sebebi var. Bu modellerin yayıncıları açgözlü seçim (sıcaklık 0) önermiyor. Ayrıca uzun düşünme 8192 tokenlik bağlama sığmıyor; sınır aşılınca soru metni bağlamdan düşüyor.

Bu yüzden düşünen modeller kendi önerilen ayarlarıyla çalışır:
- sıcaklık 0,6, top_p 0,95, Qwen3 için ayrıca top_k 20;
- tekrarlanabilirlik için sabit tohum (`llmath/config.py`, `REASONING`).

Bağlam önce 16.384 tokene çıkarıldı. Ama 8 GB'lık RTX 5060'ta bu boyutta 8B'lik bir modelin %20'si işlemciye taşındı ve hız saniyede 65 tokenden 24 tokene düştü. 9.216'da bile model karta tam sığmadı. Bu yüzden bağlam 8.192'de kaldı. Çıktı en fazla 7.680 tokendir; böylece uzun bir cevap bağlamı aşıp soruyu dışarı itmek yerine temiz biçimde kesilir.

Öteki modeller main-1'deki gibi sıcaklık 0 ile çalışır. LLM-hakem de her zaman sıcaklık 0 ile çalışır. Her çalıştırmada kullanılan ayarlar çalıştırma kaydına (`config.sampling`) yazılır.

Yeni ayarlarla ölçüm (`dusunen-olcum-3`, 22 Ekim 2026, aynı 20 soru):

| Model | CoT (ilk ölçüm → yeni) | PoT (ilk ölçüm → yeni) | Ort. süre CoT / PoT | Kesilen CoT / PoT |
| --- | --- | --- | --- | --- |
| Qwen3 8B, düşünme açık | 19 → 18 | 15 → 18 | 52 / 53 sn | 2 / 1 |
| Phi-4-mini-reasoning | 11 → 18 | 0 → 7 | 30 / 45 sn | 3 / 5 |
| DeepSeek-R1 8B | 11 → 14 | 0 → 11 | 65 / 63 sn | 6 / 6 |
| *Karşılaştırma: Qwen3 8B, düşünme kapalı (main-1)* | 17 | 15 | 13 / 5 sn | 2 / 0 |

Tekrar döngüleri büyük ölçüde ortadan kalktı. Phi'nin PoT'si hâlâ çoğunlukla kod üretmiyor. DeepSeek-R1'in uzun düşünmesi bazı MATH sorularında 7.680 token sınırına takılıyor. Bu sürelerle 500 sorunun CoT'si model başına 4–9 saat sürüyor.

Bu ölçüme göre ana sette üç model de CoT ile koşuldu. Qwen3'ün düşünen hâli ayrıca PoT ile koşuldu. Phi PoT ile koşulmadı, çünkü PoT'si çalışmıyor; bu da bir bulgu olarak raporlanır.

İngilizce ve şablon soruları main-1'de 23 Ekim 2026'da bitti (CoT):

| Model | GSM8K İng. | MATH İng. | Şablon | MATH'te ort. süre | MATH'te kesilen |
| --- | --- | --- | --- | --- | --- |
| *Qwen3 8B, düşünme kapalı (karşılaştırma)* | 117/120 | 68/80 | 97/100 | 13 sn | 3 |
| Qwen3 8B, düşünme açık | 119/120 | 71/80 | 99/100 | 54 sn | 8 |
| Phi-4-mini-reasoning | 116/120 | 67/80 | 79/100 | 33 sn | 13 |
| DeepSeek-R1 8B | 108/120 | 34/80 | 89/100 | 89 sn | 46 |

Qwen3'ün düşünen hâli PoT ile 119/120, 67/80 ve 100 şablon sorusunda 89 doğru yaptı.

DeepSeek-R1 8B bu donanımda her alt kümede hem en yavaş hem de en az doğru model oldu. MATH'teki 46 yanlışının hepsi, çıktının 7.680 token sınırında kesilmesinden geliyor. Aynı Qwen3-8B tabanından gelen Qwen3, düşünme kapalıyken MATH'te DeepSeek'ten yaklaşık 7 kat hızlı ve iki kat doğru. Bu sonuç yalnızca DeepSeek-R1'in 8B damıtılmış sürümü ve 8 GB'lık ekran kartı (8.192 token bağlam) için geçerlidir. DeepSeek'in büyük modelleri hakkında bir şey söylemez.

Yazar bu yüzden, Türkçe sonuçları görmeden, DeepSeek'in yeni Türkçe koşusunu GSM8K ile sınırladı (23 Ekim 2026). Türkçe MATH büyük ölçüde token sınırını ölçerdi. Kapsam dışı bırakılan kısım `llmath/config.py` içindeki `OUT_OF_SCOPE` sözlüğündedir. Kapsam denetimi bu kısmı "eksik" değil "kapsam dışı" diye gösterir.

## Hata etiketleme (`llmath/taxonomy.py`)

Her yanlış cevapta ilk hatalı adım bulunur. Ardından iki etiket verilir: hatanın çıktıda göründüğü aşama ve hata türü (kod kitabı j0.6).

- **Aşamalar** Newman'dan uyarlanmıştır: okuma, anlama, dönüştürme, işlem, kodlama. Çözüm çıktısında gözlenebilen hatayı sınıflandırır; modelin içsel süreci hakkında bir iddia taşımaz.
- **Hata türleri E1–E12'dir.** E1–E9 Li vd. (2024)'ten alındı, E10–E12 bu projede eklendi.
- **E10, dilsel ya da sayısal bir gösterimi yanlış yorumlamaktır.** Türkçe ve İngilizce sorulara aynı tanımla uygulanır. Alt türleri: E10a sayı gösterimi (ondalık ya da binlik ayırıcı, kesir ve yüzde yazımı), E10b nicelik ve karşılaştırma ifadesi (en az/en çok, at least/at most), E10c öteki sözcük, ek ve kalıplar. Hata bir dilin yerel sayı yazımından doğduysa (Türkçe ondalık virgül gibi) ayrıca "yerel" işaretlenir. Örnekler: Türkçe "6,5" → `Rational(6, 5)`; İngilizce "12,450" → 12 ve 450.
- **"Belirlenemedi":** Tür de aşama da bu değeri alabilir.
- **Ölçüm etiketleri:** İki etiket model hatası sayılmaz. Y1 "cevap aslında doğru" doğrulayıcının yanlış negatiflerini, Y2 "soru ya da cevap anahtarı hatalı" veri hatalarını kaydeder.

Her türün tanımı ve örneği kod kitabındadır (`python -m llmath.taxonomy`).

**Kesilmiş çıktılar:** Yarıda kalma bir hata türü değildir. Her cevabın çalıştırma durumu (`tamamlandi`, `token_siniri`, `zaman_asimi`), saklanan bitiş nedeninden ve program hatasından otomatik hesaplanır. Kesilmiş bir çıktıda kesilmeden önce görünür bir hata varsa o etiketlenir; yoksa tür ve aşama "belirlenemedi" olur.

**Kod kitabı j0.6 (7 Kasım 2026):**
- **Kod adları:** H1–H13 kodları E1–E12'ye çevrildi. Böylece hata kodları araştırma önerisindeki H1, H2 ve H4 hipotezleriyle karışmaz.
- **E10:** Eski H10 ("Türkçe ifadeyi yanlış yorumlama") iki dile genişletildi ve alt türlere ayrıldı.
- **H13:** Kaldırıldı; yerini çalıştırma durumu aldı.
- **Eski etiketler:** j0.5'e kadar verilen etiketler silinmedi ve adlarıyla durur (ör. `llm:gemini-flash-lite/j0.5`). Analizler onları `taxonomy.read_label()` ile güncel kodlarla okur: H1–H12 → E1–E12, H13 → belirlenemedi. Eski H10 etiketlerinin alt türü yoktur.
- **Sürüm adı:** Öneride bu sürümün adı j0.4'tü. j0.4 ve j0.5 adları kayıtlı etiketlerde zaten kullanıldığı için sürüm j0.6 oldu.

Not: Bu plan 2209-A önerisiyle güncellendi; insan örneklemi main-2'den, aynı sorunun iki dildeki cevapları birlikte olacak biçimde seçilecek (en az 240 yanlış cevap). Etiketleme arayüzün **Hata etiketleme** sayfasından yapılır. Yanlış cevaplar sabit bir rastgele sırayla gelir, böylece ilk N etiket rastgele bir örneklem olur. Başka etiketleyicilerin ve LLM-hakemin etiketleri gösterilmez. LLM-hakem bütün yanlışlara ön etiket verir. Uyumu ölçmek için insan etiketleri main-1'in GSM8K (P1) ve şablon (P3) sorularındaki 91 yanlış cevabın tamamına verilir (hedef 90). MATH (P2) yarışma soruları yalnız etiketleyen eminse etiketlenir. Bu yüzden MATH sorularındaki hata türleri yalnız LLM-hakemle belirlenmiş olur; bu bir sınırlılıktır. Sayfa main-1 ve "P1 + P3" seçimiyle açılır. Okunacak çözümü olmayan satırlar (düzeltme çalıştırmasının karar satırları) kuyruğa girmez.

**LLM-hakem** (`llmath/judge.py`) soruyu, cevap anahtarını, numaralı çözüm adımlarını (PoT'de kod satırlarını), program çıktısını, doğrulayıcının kararını ve çalıştırma durumunu kod kitabıyla birlikte görür. JSON olarak hata türünü, E10 için alt türü ve "yerel" işaretini, aşamayı, ilk hatalı adımı ve kısa bir gerekçeyi verir. Adımlar etiketleme sayfasındakiyle aynı biçimde numaralanır, böylece insan ve hakem aynı adım numarasını kullanır. Etiketler `llm:<hakem>/<sürüm>` adıyla saklanır (şu an `j0.6`); istem ya da kod kitabı değişince sürüm artırılır, eski etiketler karşılaştırma için kalır. Hakem, cevabı veren modelle aynı aileden olamaz: modeller kendi ailelerinin çıktısına daha hoşgörülü davranabildiği için Gemini, Gemini'nin cevaplarını etiketlemez. Damıtılmış modeller temel modelin ailesinden de sayılır; örneğin Ollama'daki DeepSeek-R1 8B, Qwen3-8B üzerine kurulu olduğu için Qwen'le aynı aileden kabul edilir. İnsan etiketleriyle uyum `--agreement` ile hesaplanır (hata türü ve aşama için Cohen kappa, ilk hatalı adımda birebir uyum).

Aşağıdaki tarihçe j0.6 öncesine aittir ve eski kodları (H) kullanır. İlk denemede (j0.1) hakem, "8,4 → `Rational(8, 4)`" gibi ondalık virgül hatalarını H10 yerine H3'e koydu; H3'ün örneğinde de ondalıklı bir sayı vardı. Bunun üzerine H3'ün tanımına "Türkçe sayı yazımından doğan yanlış okumalar H10'dur" kuralı eklendi ve örneği tam sayıyla değiştirildi. Kod kitabı 21 Ekim 2026'da baştan sona gözden geçirildi (j0.3). Bu gözden geçirmede şunlar değişti:
- H10'un olağan aşaması "okuma" oldu.
- H11 yalnız çalışmayan kodu ya da koda yanlış aktarılan planı kapsıyor.
- Çözüm sırasındaki birim hatası H5, son cevabın yanlış birimde verilmesi H12 sayılıyor.
- Sorudaki bir veriyi hiç kullanmamak H8'e girdi.
- Sorulanı yanlış anlayıp başka bir nicelik hesaplamak H6'ya girdi.

Qwen'in hatalarını Gemini 3.5 Flash-Lite, Gemini'nin hatalarını yerel Qwen3 8B (düşünme açık) etiketledi. Gemini Flash daha güçlü olsa da ücretsiz katmanda günde yalnız 20 istek verdiği için kullanılmadı. Flash ile Flash-Lite'ın ortak 18 cevaptaki uyumu orta düzeyde (kappa 0,53), yani hakem seçimi etiketleri etkiliyor.

**Hakem düzeni (yazarın kararı, 23 Ekim 2026).** Hakem, etiketlediği modelden daha üst bir seviyeden olmalı. Seviyeler şöyle:
- yerel 8B modeller;
- ucuz API modelleri;
- üst seviye API modelleri.

Bütün hatalar API modelleri eklenince tek bir **ana hakemle**, üst seviye bir modelle etiketlenir. Ana hakemin ailesindeki modelleri ikinci bir üst seviye model etiketler. Böylece modeller arasındaki hata türü farklarına hakem farkı karışmaz. İnsan etiketleri de tek bir hakemin güvenilirliğini ölçer. Üst seviye modelleri ancak başka aileden eşdeğer bir model etiketleyebilir; bu bir sınırlılıktır.

Yukarıdaki etiketler silinmedi. Raporda "zayıf hakem" karşılaştırması için kullanılır, hata türü sonuçları için kullanılmaz. Gemini'nin hatalarını yerel Qwen3'ün etiketlemesi bu kurala zaten aykırıdır.

## Geri bildirimle düzeltme (`llmath/refine.py`)

Başlangıç noktası, modelin önceki bir çalıştırmadaki CoT ve PoT cevaplarıdır. Cevap anahtarı modele hiçbir aşamada gösterilmez.

- **F1, çalıştırma geri bildirimi:** Cevap üretmeyen PoT programı (kod yok, sandbox reddi, çalışma hatası, zaman aşımı, boş çıktı) hata mesajıyla birlikte modele geri gönderilir; en fazla iki tur.
- **F2, tutarlılık geri bildirimi:** CoT ve PoT cevapları hâlâ uyuşmuyorsa ya da biri eksikse model iki çözümü birlikte görür ve soruyu yeniden çözer.

İki cevap uyuşursa CoT cevabı kabul edilir, uyuşmazsa F2'nin cevabı. Her model çağrısı ayrı satır olarak saklanır (`pot_fix`, `consistency`), nihai karar da `refine` stratejisiyle. Böylece düzeltme; CoT, PoT ve kademeli çözümle aynı sorularda karşılaştırılabilir. Kademeli çözümden farkı, uyuşmazlığı güçlü bir modele göndermek yerine modelin kendisine çözdürmesidir. Hata mesajlarındaki yerel dosya yolları modele gönderilmeden önce silinir.

**İlk sonuç (Gemini 3.5 Flash-Lite, main-1 cevapları).**
- **F1:** Çalışmayan 27 programın hepsi düzeltme turundan sonra çalıştı, 18'i doğru cevap verdi. PoT doğruluğu %90,8'den %94,4'e çıktı.
- **F2:** Etkisi sınırlı kaldı. CoT ile PoT'nin uyuşmadığı 28 soruda model 3 yanlış cevabı düzeltti, 5 doğru cevabı bozdu.
- **Toplam:** Düzeltilmiş cevapların doğruluğu %97,4 (487/500). Tek başına CoT %97,8 (p = 0,727). Ek maliyet 59 çağrıdır.

Gerçek bir hata mesajı (F1) işe yarıyor; Gemini'de modelin iki çözümünü karşılaştırıp karar vermesi (F2) CoT'tan iyi değil. Bu, dış bir geri bildirim olmadan öz-düzeltmenin akıl yürütmeyi güvenilir biçimde iyileştirmediği bulgusuyla (Huang vd., 2024) uyumlu.

**Qwen3 8B (yerel, main-1 cevapları).** Sonuç Gemini'nin tersi:
- **F1:** Çalışmayan 45 programın 30'u çalıştı, 16'sı doğru cevap verdi. PoT %78,8'den %82,0'ye çıktı.
- **F2:** Uyuşmayan 110 soruda model 15 yanlışı düzeltti, hiçbir doğruyu bozmadı.
- **Toplam:** Düzeltilmiş cevaplar %92,4 (462/500). Tek başına CoT %89,4 (McNemar 15'e 0, p < 0,001). Ek maliyet 176 yerel çağrıdır.
- **Kademeli çözümle karşılaştırma:** Uyuşmazlığı güçlü modele gönderen kademeli çözüm aynı sorularda hâlâ açıkça daha iyi: %97,4, 126 Gemini çağrısıyla (29'a 4, p < 0,001).

Yani zayıf model için öz-düzeltme ücretsiz ve anlamlı bir kazanç sağlıyor, güçlü modelde ise kazanç yok.

## Klasör yapısı

```
llmath/     çekirdek: ayarlar, LLM erişimi, istemler, çözücü, çıkarım, normalleştirme, doğrulama, sandbox,
            veritabanı, hata taksonomisi, kademeli çözüm, geri bildirimle düzeltme, LLM-hakem
api/        FastAPI servisi
ui/         Streamlit arayüzü (soru çözme, sonuçlar, hata etiketleme)
scripts/    veri seti üretimi, çalıştırma raporu
data/       soru setleri (JSONL)
tests/      birim testleri
```

## Güvenlik notu

PoT stratejisinde modelin yazdığı kod ayrı bir Python sürecinde çalışır. Yalnız dosya, ağ ya da süreç erişimi olmayan hesaplama modüllerine izin verilir: `math`, `fractions`, `decimal`, `sympy`, `itertools`, `collections`, `datetime` vb. Ayrıca süre sınırı vardır ve süreç API anahtarlarını göremez. Bu pilot düzeyinde bir korumadır; tam yalıtım (ağsız Docker konteyneri) sonraki aşamada eklenecek.

## Lisans

Kod MIT lisanslıdır (`LICENSE`). Veri setlerinin lisansları yukarıdaki tabloda belirtilmiştir.
