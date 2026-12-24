#!/bin/sh
# LLMath'i başlatır ve tarayıcıda açar (macOS ve Linux). Durdurmak için bu pencerede Ctrl+C.
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then echo "Önce kurulum: sh kur.sh"; exit 1; fi
ADRES=http://127.0.0.1:8000
( until curl -s -f -o /dev/null "$ADRES/health"; do sleep 1; done
  echo "LLMath: $ADRES"
  if [ "$(uname)" = "Darwin" ]; then open "$ADRES"; elif command -v xdg-open >/dev/null 2>&1; then xdg-open "$ADRES" >/dev/null 2>&1; fi ) &
PYTHONIOENCODING=utf-8 exec .venv/bin/python -m uvicorn api.main:app --port 8000 --log-level warning
