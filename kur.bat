@echo off
rem LLMath kurulumu. Proje klasorunde cift tiklayin; yonetici izni gerekmez.
rem kur.bat            -> uygulama ve gomulu model (Ollama gerekmez)
rem kur.bat modelsiz   -> yalniz uygulama (kayitli cozumler, sonuclar ve alistirma calisir)
rem kur.bat arastirma  -> deney araclarinin tum paketleri ve Ollama ile Qwen3 8B (5,2 GB)
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo Python 3.12 bulunamadi. Su komutla kurup bu dosyayi yeniden calistirin:
    echo    winget install --id Python.Python.3.12 --scope user
    exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Sanal ortam olusturuluyor...
    py -3.12 -m venv .venv || exit /b 1
)
set "LISTE=requirements-app.txt"
if /i "%~1"=="arastirma" set "LISTE=requirements.lock.txt"
echo [2/3] Paketler kuruluyor, birkac dakika surebilir...
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -q -r %LISTE% || exit /b 1

if /i "%~1"=="modelsiz" goto done
if /i "%~1"=="arastirma" goto research
echo [3/3] Gomulu model indiriliyor ve deneniyor...
.venv\Scripts\python.exe -m llmath.get_model || echo Model hazirlanamadi; uygulama kayitli cozumlerle acilir.
goto done

:research
set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
if not exist "%OLLAMA%" (
    echo [3/3] Ollama bulunamadi. Kurup bu dosyayi yeniden calistirin:
    echo    winget install --id Ollama.Ollama
    goto done
)
echo [3/3] Yerel model indiriliyor: qwen3:8b, 5.2 GB
"%OLLAMA%" pull qwen3:8b || echo Model indirilemedi; uygulama kayitli cozumlerle calisir.
:done
echo.
echo Kurulum bitti. Baslatmak icin baslat.bat dosyasini calistirin.
