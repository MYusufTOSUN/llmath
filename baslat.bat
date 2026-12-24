@echo off
rem LLMath: uygulamayi baslatir ve tarayicida acar. Cift tiklayarak calistirin.
rem baslat.bat telefon -> ayni Wi-Fi agindaki telefonlar da QR kodla baglanabilir
rem baslat.bat etiket  -> eski arastirma ekrani (Streamlit)
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
set PYTHONIOENCODING=utf-8
if not exist "%PY%" (
    echo Sanal ortam bulunamadi. Once kur.bat dosyasini calistirin.
    pause
    exit /b 1
)

rem Canli cozum icin Ollama gerekir; yoksa uygulama kayitli cozumlerle acilir.
tasklist /fi "imagename eq ollama.exe" | find /i "ollama.exe" >nul
if errorlevel 1 if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" (
    echo Ollama baslatiliyor...
    start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
)

curl -s -f -o nul http://127.0.0.1:8000/health && goto ready
echo LLMath baslatiliyor...
set "HOST=127.0.0.1"
if /i "%~1"=="telefon" (
    set "HOST=0.0.0.0"
    set "LLMATH_PHONE_PORT=8000"
)
start "LLMath" cmd /k %PY% -m uvicorn api.main:app --host %HOST% --port 8000
set /a tries=0
:wait
rem ping ~1 sn bekler; timeout komutu konsol girdisi olmadan calismaz
ping -n 2 127.0.0.1 >nul
curl -s -f -o nul http://127.0.0.1:8000/health && goto ready
set /a tries+=1
if %tries% lss 60 goto wait
echo Uygulama 60 saniyede acilmadi; "LLMath" penceresindeki hataya bakin.
pause
exit /b 1
:ready

if /i "%~1"=="etiket" (
    start "LLMath arastirma" cmd /k %PY% -m streamlit run ui/app.py
    exit /b 0
)
start "" http://127.0.0.1:8000
echo LLMath: http://127.0.0.1:8000
echo Kapatmak icin "LLMath" penceresini kapatin.
ping -n 6 127.0.0.1 >nul
