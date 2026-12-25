"""Build the portable Windows folder: Python, the app and the built-in engine with its model, nothing to install.

Copy the folder to another computer (or a USB stick) and double-click LLMath.bat; no internet is needed.
Run `python -m llmath.get_model` first. Without a model the app still opens with the recorded solutions.

Örnek: python scripts/make_portable.py --out C:\\llmath_egitim\\LLMath
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llmath.get_model import add_windows_libraries  # noqa: E402

PYTHON_URL = "https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip"
APP_PORT = 8321   # not the usual one, so an installed LLMath is not disturbed
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc")

START = f"""@echo off
rem LLMath (tasinabilir): cift tiklayin. Kurulum ve internet gerekmez.
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
curl -s -f -o nul http://127.0.0.1:{APP_PORT}/health && goto ready
echo LLMath aciliyor, ilk acilis bir dakika surebilir...
if exist "uygulama\\runtime\\llmath.gguf" if not exist "uygulama\\runtime\\ayar.json" (
    echo Model bu bilgisayarda deneniyor...
    "python\\python.exe" -m llmath.get_model --dene
)
start "LLMath" /min "python\\python.exe" -m uvicorn api.main:app --port {APP_PORT} --log-level warning
set /a tries=0
:wait
ping -n 2 127.0.0.1 >nul
curl -s -f -o nul http://127.0.0.1:{APP_PORT}/health && goto ready
set /a tries+=1
if %tries% lss 120 goto wait
echo Uygulama acilmadi; gorev cubugundaki "LLMath" penceresindeki hataya bakin.
pause
exit /b 1
:ready
start "" http://127.0.0.1:{APP_PORT}
echo LLMath: http://127.0.0.1:{APP_PORT}
echo Kapatmak icin gorev cubugundaki "LLMath" penceresini kapatin.
ping -n 6 127.0.0.1 >nul
"""


def add_python(out: Path, cache: Path) -> None:
    """Python's embeddable build plus only the packages the app itself loads, in the locked versions."""
    archive = cache / PYTHON_URL.rsplit("/", 1)[1]
    if not archive.exists():
        archive.write_bytes(httpx.get(PYTHON_URL, timeout=120).raise_for_status().content)
    print("Python", hashlib.sha256(archive.read_bytes()).hexdigest()[:16], flush=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(out / "python")
    (out / "python" / "python312._pth").write_text(
        "python312.zip\n.\nLib\\site-packages\n..\\uygulama\nimport site\n", encoding="ascii")
    site = out / "python" / "Lib" / "site-packages"
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--only-binary=:all:",
                    "--target", str(site), "-r", str(ROOT / "requirements-app.txt")], check=True)
    subprocess.run([str(out / "python" / "python.exe"), "-m", "compileall", "-q", str(site)], check=False,
                   stdout=subprocess.DEVNULL)


def add_app(out: Path) -> None:
    app = out / "uygulama"
    for name in ("api", "llmath", "web", "migrations"):
        shutil.copytree(ROOT / name, app / name, ignore=SKIP)
    shutil.copy2(ROOT / "alembic.ini", app / "alembic.ini")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    (out / "LLMath.bat").write_text(START.replace("\n", "\r\n"), encoding="ascii", newline="")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f"{out} zaten var; başka bir klasör verin ya da onu kendiniz silin.")
    out.mkdir(parents=True)
    add_app(out)
    add_python(out, out.parent)
    if (ROOT / "runtime" / "llmath.gguf").exists():
        # the speed test's result belongs to this computer, so it is left out; "auto" is the default
        shutil.copytree(ROOT / "runtime", out / "uygulama" / "runtime", ignore=shutil.ignore_patterns("ayar.json", "*.log"))
        add_windows_libraries(out / "uygulama" / "runtime" / "llama", always=True)     # the other computer may lack them
    else:
        print("Model yok: önce python -m llmath.get_model çalıştırın. Paket yalnız kayıtlı çözümlerle açılır.")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9
    print(f"{out}: {size:.2f} GB")


if __name__ == "__main__":
    main()
