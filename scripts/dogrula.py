"""Kullanım kılavuzundaki 1. senaryoyu çalışan uygulamada dener. Önce uygulamayı başlatın.

    Windows       : .venv\\Scripts\\python.exe scripts\\dogrula.py
    macOS / Linux : .venv/bin/python scripts/dogrula.py
"""

import json
import sys
import urllib.error
import urllib.request

ADDRESS = "http://127.0.0.1:8000"
QUESTION, EXPECTED = "2,5 kg elma 86,25 TL tutuyor. 4 kg elma kaç TL eder?", "138"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"Soru: {QUESTION}\nÇözülüyor; ekran kartı olmayan bilgisayarda bir iki dakika sürebilir...", flush=True)
    body = json.dumps({"text": QUESTION}).encode()
    request = urllib.request.Request(ADDRESS + "/app/solve", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=900) as reply:
            last = json.loads(reply.read().decode().strip().splitlines()[-1])
    except urllib.error.HTTPError as error:
        print(f"Uygulama soruyu çözemedi ({error.code}): {error.read().decode(errors='replace')[:300]}")
        return 1
    except OSError as error:
        print(f"Uygulamaya ulaşılamadı ({ADDRESS}). Önce uygulamayı başlatın. Ayrıntı: {error}")
        return 1
    if "outcome" not in last:
        print("Uygulama soruyu çözemedi:", last.get("message", last))
        return 1
    outcome = last["outcome"]
    label = "Güvenilir" if outcome["label"] == "guvenilir" else "Şüpheli"
    print(f"Beklenen: {EXPECTED}, Güvenilir\nBulunan : {outcome['answer']}, {label} ({outcome['seconds']} sn)")
    passed = outcome["answer"] == EXPECTED and label == "Güvenilir"
    print("Doğrulandı." if passed else "Sonuç beklenenden farklı.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
