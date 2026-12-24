#!/bin/sh
# LLMath kurulumu (macOS ve Linux). Kullanım: sh kur.sh          -> uygulama + gömülü model
#                                             sh kur.sh modelsiz -> kayıtlı çözümlerle açılır
set -e
cd "$(dirname "$0")"
PY=""
for aday in python3.12 python3.13 python3; do
    if command -v "$aday" >/dev/null 2>&1 && "$aday" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then PY="$aday"; break; fi
done
if [ -z "$PY" ]; then
    echo "Python 3.12 bulunamadı. macOS: brew install python@3.12 ya da https://www.python.org/downloads/"
    exit 1
fi
echo "[1/3] Sanal ortam: $("$PY" --version)"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
echo "[2/3] Paketler kuruluyor, birkaç dakika sürebilir..."
.venv/bin/python -m pip install --disable-pip-version-check -q -r requirements-app.txt
if [ "$1" = "modelsiz" ]; then echo "Kurulum bitti. Başlatmak için: sh baslat.sh"; exit 0; fi
echo "[3/3] Gömülü model"
.venv/bin/python -m llmath.get_model || echo "Model hazırlanamadı; uygulama kayıtlı çözümlerle açılır."
echo "Kurulum bitti. Başlatmak için: sh baslat.sh"
