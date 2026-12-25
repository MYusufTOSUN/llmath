# LLMath: Kurulum ve çalıştırma

## Görev

Aşağıdaki teslim sürümünü yeni bir klasöre indir. Gerekli yazılımların sürümlerini kontrol et. Bağımlılıkları projeye özel ortamda kur, uygulamayı başlat ve PDF kullanım kılavuzundaki örneği doğrula.

Eksik bir bilgi varsa sor. Mevcut dosyaların üzerine yazmadan, sistem ayarlarını değiştirmeden veya yönetici izni gerektiren bir işlem yapmadan önce onay iste. Bir adım başarısız olursa hatayı gizli bilgileri çıkartarak bildir.

## 1. Proje ve çalışma ortamı

- **Projenin amacı:** Matematik sorularını yerel bir dil modeliyle iki ayrı yöntemle çözmek, cevabı SymPy ile denetlemek ve ne kadar güvenilir olduğunu göstermek.
- **Teslim sürümü:** v1.0, https://github.com/MYusufTOSUN/llmath/tree/v1.0 (ZIP: https://github.com/MYusufTOSUN/llmath/archive/refs/tags/v1.0.zip)
- **İşletim sistemi ve terminal:** Windows 11 (PowerShell), macOS (Apple işlemcili, Terminal) ve Ubuntu Linux (bash) üzerinde denendi. Intel işlemcili Mac'te uygulama açılır, ancak canlı çözüm çalışmaz.
- **Gereksinimler:**
  - Python 3.12 ya da 3.13
  - Git (yoksa ZIP dosyası indirilebilir)
  - En az 8 GB bellek ve yaklaşık 5 GB boş disk alanı
  - Kurulum sırasında internet. Kurulumdan sonra internet gerekmez.
  - Ekran kartı zorunlu değildir. Varsa kurulum bunu kendisi algılar ve çözüm hızlanır.
- **Bağımlılık dosyası:** `requirements-app.txt` (sürümler `requirements.lock.txt` içinde sabittir)
- **Ek dosyalar:** Dil modeli (LLMath 4B, 2,5 GB) ve onu çalıştıran llama.cpp motoru kurulum betiği tarafından `runtime` klasörüne indirilir. Elle indirme gerekmez.
- **Parola ya da API anahtarı:** Gerekmez.

## 2. İndirme ve kurulum

Python sürümünü kontrol et:

```text
Windows        : py -3.12 --version     (yoksa: winget install --id Python.Python.3.12 --scope user)
macOS / Linux  : python3 --version      (macOS'ta yoksa: brew install python@3.12)
```

### Windows (PowerShell)

```powershell
git clone --branch v1.0 --depth 1 https://github.com/MYusufTOSUN/llmath.git
cd llmath
.\kur.bat
```

### macOS ve Linux

```bash
git clone --branch v1.0 --depth 1 https://github.com/MYusufTOSUN/llmath.git
cd llmath
sh kur.sh
```

Kurulum betiği `.venv` klasöründe projeye özel bir Python ortamı oluşturur, paketleri kurar, modeli indirir ve kısa bir hız denemesi yapar. Süre internet hızına bağlıdır; model dışındaki adımlar birkaç dakika sürer. İndirme yarıda kalırsa aynı komut yeniden çalıştırılır, indirme kaldığı yerden sürer.

Yapılandırma dosyası, ortam değişkeni ya da veritabanı kurulumu gerekmez.

## 3. Çalıştırma

```text
Windows        : .\baslat.bat
macOS / Linux  : sh baslat.sh
```

Tek bir servis vardır. Uygulama http://127.0.0.1:8000 adresinde açılır ve tarayıcı kendiliğinden gelir. İlk ekranda "Sorunu yaz" kutusu, örnek soru düğmeleri ve çözülmüş bir örnek görünür. Model, ilk soru sorulduğunda belleğe yüklenir; bu yüzden ilk soru biraz daha uzun sürer.

## 4. Yazılı kullanım kılavuzundaki örneği doğrulama

- **Kılavuz:** `LLMath_Kullanim_Kilavuzu.pdf`, "Senaryo 1: Ondalık sayılı bir alışveriş sorusu"
- **Örnek girdi:** `2,5 kg elma 86,25 TL tutuyor. 4 kg elma kaç TL eder?`
- **İşlem:**
  1. **Çöz** sayfasında soruyu "Sorunu yaz" kutusuna yaz.
  2. **Sayı koruması** ve **Derin düşünme** açık kalsın.
  3. **Çöz** düğmesine bas.
- **Beklenen çıktı:** Cevap **138**, etiket **Güvenilir**. Üstteki ilk adımda `2,5 → 2.5, 86,25 → 86.25` yazısı görünür.

Aynı örnek, uygulama açıkken ikinci bir terminalde komutla da denenebilir:

```text
Windows        : .venv\Scripts\python.exe scripts\dogrula.py
macOS / Linux  : .venv/bin/python scripts/dogrula.py
```

Beklenen son satır: `Doğrulandı.`

Gerçek çıktıyı beklenen sonuçla karşılaştır. Uygulamanın nerede çalıştığını ve hangi adımları doğruladığını kısaca bildir. Elle yapılması gereken bir işlem varsa bunu kullanıcıya açıkla.

Çözüm ekran kartıyla birkaç saniye, yalnız işlemciyle bir iki dakika sürebilir.

## 5. Durdurma

- **Windows:** Başlatma sırasında açılan "LLMath" adlı pencere kapatılır.
- **macOS / Linux:** `sh baslat.sh` komutunun çalıştığı terminalde `Ctrl+C` tuşlarına basılır.

Model de uygulamayla birlikte kapanır, arka planda çalışan bir servis kalmaz. Uygulama sorulan soruları kaydetmez, bu nedenle durdurma veri kaybına yol açmaz. Tamamen kaldırmak için proje klasörü silinir.
