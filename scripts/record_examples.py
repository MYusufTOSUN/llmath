"""Record the example questions of the web app with a live model, so that they also play without one.

Each example keeps the events of llmath.pipeline.solve_events (tokens joined into larger pieces), and the
app marks a replayed solution as recorded. Çalıştırma: python scripts/record_examples.py [--model qwen3-8b]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llmath.config import MODELS  # noqa: E402
from llmath.pipeline import solve_events  # noqa: E402

OUT = ROOT / "web" / "data" / "examples.json"
EXAMPLES = [
    ("Benzin faturası", "Bir araç 100 km'de 6,4 litre benzin tüketiyor. Benzinin litresi 52,5 TL olduğuna göre "
                        "250 km'lik bir yolculuğun benzin masrafı kaç TL'dir?"),
    ("Havuz problemi", "Bir musluk boş bir havuzu 6 saatte dolduruyor, dipteki gider ise dolu havuzu 9 saatte "
                       "boşaltıyor. Havuz boşken ikisi birlikte açılırsa havuz kaç saatte dolar?"),
    ("Olasılık", "Bir torbada 5 kırmızı ve 3 mavi top vardır. Torbadan geri konulmadan art arda iki top çekiliyor. "
                 "Çekilen toplardan birinin kırmızı, birinin mavi olma olasılığı kaçtır?"),
    ("İkinci derece denklem", "x² - 7x + 10 = 0 denkleminin köklerinin kareleri toplamı kaçtır?"),
    ("Kumaş alışverişi", "Metresi 84,5 TL olan kumaştan 3,2 metre, metresi 46,25 TL olan astardan 2,4 metre alan "
                         "bir terzi toplam kaç TL öder?"),
    ("Yaş problemi", "Bir annenin yaşı, kızının yaşının 4 katıdır. 6 yıl sonra annenin yaşı kızının yaşının 3 katından "
                     "2 eksik olacaktır. Anne bugün kaç yaşındadır?"),
]


def compact(events, size: int = 24):
    """Join consecutive tokens of a stage into pieces of about `size` characters; long thinking is shortened."""
    out, thinking = [], 0
    for event in events:
        if event["type"] == "token":
            if event["kind"] == "thinking":
                thinking += len(event["text"])
                if thinking > 2500:
                    continue
            last = out[-1] if out else {}
            if last.get("type") == "token" and (last["stage"], last["kind"]) == (event["stage"], event["kind"]) \
                    and len(last["text"]) < size:
                last["text"] += event["text"]
                continue
            event = dict(event)
        elif event["type"] == "result":
            for method in event["outcome"]["methods"].values():
                method["text"] = method["text"][:8000]
        out.append(event)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Web uygulamasının örnek çözümlerini kaydet")
    parser.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    args = parser.parse_args()
    items = []
    for name, text in EXAMPLES:
        events = compact(solve_events(text, MODELS[args.model]))
        outcome = events[-1]["outcome"]
        print(f"{name}: {outcome['answer']} · {outcome['label']} · {outcome['seconds']} sn", flush=True)
        items.append({"name": name, "text": text, "model": args.model, "events": events})
    OUT.write_text(json.dumps(items, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}  {OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
