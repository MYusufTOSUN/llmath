"""Add the trained LoRA to the full-precision base weights, one tensor at a time (16 GB RAM is enough).

Örnek: python training/merge.py --base C:\\llmath_egitim\\qwen3-8b --lora C:\\llmath_egitim\\lora --out C:\\llmath_egitim\\birlesik
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--lora", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads((args.lora / "adapter_config.json").read_text(encoding="utf-8"))
    scale = config["lora_alpha"] / config["r"]
    lora = safe_open(str(args.lora / "adapter_model.safetensors"), "pt")
    pairs = {}
    for key in lora.keys():
        name = key.replace("base_model.model.", "", 1)
        for side in ("lora_A", "lora_B"):
            for end in (f".{side}.weight", f".{side}.default.weight"):
                if name.endswith(end):
                    pairs.setdefault(name[: -len(end)] + ".weight", {})[side] = key
    args.out.mkdir(parents=True, exist_ok=True)
    used = 0
    for shard in sorted(args.base.glob("*.safetensors")):
        tensors = {}
        with safe_open(str(shard), "pt") as source:
            for name in source.keys():
                weight = source.get_tensor(name)
                if name in pairs:
                    a, b = (lora.get_tensor(pairs[name][s]).float() for s in ("lora_A", "lora_B"))
                    weight = (weight.float() + scale * (b @ a)).to(weight.dtype)
                    used += 1
                tensors[name] = weight
        save_file(tensors, str(args.out / shard.name), metadata={"format": "pt"})
        print(shard.name, "yazıldı", flush=True)
    if used != len(pairs):
        raise SystemExit(f"{len(pairs)} katmandan yalnız {used} tanesi eşleşti")
    for path in args.base.iterdir():
        if path.is_file() and path.suffix != ".safetensors":
            shutil.copy2(path, args.out / path.name)
    print(f"{used} katman birleştirildi")


if __name__ == "__main__":
    main()
