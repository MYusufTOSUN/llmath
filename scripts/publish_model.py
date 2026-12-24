"""Prepare the built-in model for a GitHub release: parts below the 2 GB limit and llmath/model.json.

Nothing is uploaded here; the script prints the command for it. The release is public.

Örnek: python scripts/publish_model.py C:/llmath_egitim/llmath-4b.gguf --name "LLMath 4B" --tag model-1 --out C:/llmath_egitim/yayin
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llmath.get_model import MODEL_CARD  # noqa: E402

RELEASES = "https://github.com/MYusufTOSUN/llmath/releases/download"


def split(source: Path, out: Path, limit: int) -> tuple[list[Path], str]:
    """The part files and the SHA-256 of the whole model."""
    out.mkdir(parents=True, exist_ok=True)
    size, whole, paths = source.stat().st_size, hashlib.sha256(), []
    count = -(-size // limit)
    with source.open("rb") as model:
        for number in range(1, count + 1):
            path = out / (source.name if count == 1 else f"{source.name}.{number}")
            left = min(limit, size - (number - 1) * limit)
            with path.open("wb") as part:
                while left:
                    block = model.read(min(left, 1 << 22))
                    part.write(block)
                    whole.update(block)
                    left -= len(block)
            paths.append(path)
    return paths, whole.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Gömülü modeli yayımlamaya hazırla")
    parser.add_argument("model", type=Path)
    parser.add_argument("--name", required=True, help="modelin görünen adı")
    parser.add_argument("--tag", required=True, help="GitHub sürüm etiketi")
    parser.add_argument("--out", type=Path, required=True, help="parçaların yazılacağı klasör")
    parser.add_argument("--limit", type=int, default=1_900_000_000)
    parser.add_argument("--card", type=Path, default=MODEL_CARD)
    args = parser.parse_args()
    paths, sha256 = split(args.model, args.out, args.limit)
    card = {"name": args.name, "sha256": sha256, "bytes": args.model.stat().st_size,
            "parts": [{"url": f"{RELEASES}/{args.tag}/{p.name}", "bytes": p.stat().st_size} for p in paths]}
    args.card.write_text(json.dumps(card, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(card, ensure_ascii=False, indent=2))
    print(f'\ngh release create {args.tag} {" ".join(p.as_posix() for p in paths)} --title "{args.name}"')


if __name__ == "__main__":
    main()
