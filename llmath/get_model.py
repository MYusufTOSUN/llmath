"""Download the built-in engine: LLMath's small model and the llama.cpp build for this computer.

Kullanım: python -m llmath.get_model            (indirir, dener, en hızlı aygıtı seçer)
          python -m llmath.get_model --gguf X   (modeli indirmek yerine eldeki dosyayı kullanır)
          python -m llmath.get_model --dene     (yalnız dener ve en hızlı aygıtı seçer)

Every file is checked against a SHA-256 kept in this repository. The files stay under runtime/; nothing is
installed on the system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import httpx

from . import engine
from .config import MODELS

BUILD = "b13368"       # llama.cpp 1.2.0
RUNTIMES = {           # (system, processor) -> official build and its SHA-256
    ("Windows", "AMD64"): (f"llama-{BUILD}-bin-win-vulkan-x64.zip",
                           "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07"),
    ("Windows", "ARM64"): (f"llama-{BUILD}-bin-win-cpu-arm64.zip",
                           "657c75770f99e64ad1be8714244af0889e68fa77cb12fc080867e497286c7598"),
    ("Darwin", "arm64"): (f"llama-{BUILD}-bin-macos-arm64.tar.gz",
                          "615d610946ca893197d29d6fe4fced29db4a65aafc06c6883617902cdf8b066c"),
    ("Linux", "x86_64"): (f"llama-{BUILD}-bin-ubuntu-x64.tar.gz",
                          "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"),
    ("Linux", "aarch64"): (f"llama-{BUILD}-bin-ubuntu-arm64.tar.gz",
                           "d8d87879ea308f4f3e6bfcd2ed2b913e39da20d1da890958607be6aa51494580"),
}
RUNTIME_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
WINDOWS_LIBRARIES = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
MODEL_CARD = Path(__file__).with_name("model.json")      # {"parts": [{"url", "bytes"}], "sha256"} of the published model
TEST = [{"role": "user", "content": "Bir kalem 12 lira. 7 kalem kaç liradır? Yalnız sonucu yaz."}]


def fetch(parts: list[dict], target: Path, sha256: str, tries: int = 6) -> None:
    """Download a file, given as one or more {"url", "bytes"} parts, and check the whole against its SHA-256.

    GitHub accepts at most 2 GB per file, so a larger model comes in parts that are written one after another.
    A dropped connection, or running the command again, goes on from where the download stopped.
    """
    if target.exists() and digest(target) == sha256:
        return
    partial, start = target.with_name(target.name + ".indiriliyor"), 0
    whole = sum(part.get("bytes", 0) for part in parts)
    for part in parts:
        for attempt in range(1, tries + 1):
            try:
                _append(part, partial, start, whole)
                break
            except httpx.TransportError as exc:
                if attempt == tries:
                    raise SystemExit(f"{target.name} indirilemedi ({exc}). Komutu yeniden çalıştırınca kaldığı yerden sürer.")
                print(f"  Bağlantı koptu, sürdürülüyor ({attempt}/{tries - 1})", flush=True)
                time.sleep(min(2 ** attempt, 20))
        start += part.get("bytes", 0)
    if digest(partial) != sha256:
        partial.unlink()
        raise SystemExit(f"{target.name} bozuk indi; komutu yeniden çalıştırın.")
    partial.replace(target)


def _append(part: dict, partial: Path, start: int, whole: int) -> None:
    """Write the missing rest of one part, which begins at byte `start` of the file."""
    have = partial.stat().st_size if partial.exists() else 0
    size = part.get("bytes")
    if size and have >= start + size:
        return
    headers = {"Range": f"bytes={have - start}-"} if have > start else {}
    with httpx.stream("GET", part["url"], headers=headers, follow_redirects=True, timeout=60) as reply:
        if reply.status_code == 416:                     # nothing is left of a part whose size is not known
            return
        reply.raise_for_status()
        resumed = reply.status_code == 206
        with partial.open("r+b" if partial.exists() else "wb") as file:
            file.seek(have if resumed else start)
            file.truncate()
            done = file.tell()
            total = whole or done + int(reply.headers.get("content-length", 0))
            shown = done * 10 // total if total and done else -1
            for block in reply.iter_bytes():
                file.write(block)
                done += len(block)
                if total and done * 10 // total > shown:
                    shown = done * 10 // total
                    print(f"  {partial.stem}: %{shown * 10} ({done / 1e6:.0f} MB)", flush=True)


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def add_windows_libraries(target: Path, always: bool = False) -> list[str]:
    """llama.cpp needs Microsoft's C++ runtime, which a fresh Windows may lack; the installer package of the same
    files (msvc-runtime) came with the app, so they are put next to the engine without administrator rights."""
    if sys.platform != "win32" or platform.machine() != "AMD64":
        return []
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    if not always and all((system / name).exists() for name in WINDOWS_LIBRARIES):
        return []
    added = []
    for name in WINDOWS_LIBRARIES:
        places = [Path(sys.prefix) / "Scripts", Path(sys.prefix), *map(Path, sys.path)]
        source = next((p / name for p in places if (p / name).is_file()), None)
        if source is None:
            print(f"  {name} bulunamadı; motor açılmazsa: winget install Microsoft.VCRedist.2015+.x64", flush=True)
            continue
        shutil.copy2(source, target / name)
        added.append(name)
    return added


def get_runtime() -> None:
    machine = (platform.system(), platform.machine())
    if engine.server_path() is not None:
        return
    if machine not in RUNTIMES:
        raise SystemExit(f"{machine[0]} {machine[1]} için hazır llama.cpp sürümü yok; Ollama ile kullanın "
                         "(README) ya da uygulamayı kayıtlı çözümlerle açın.")
    name, sha256 = RUNTIMES[machine]
    archive = engine.RUNTIME / name
    fetch([{"url": RUNTIME_URL + name}], archive, sha256)
    target = engine.RUNTIME / "llama"
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive) as z:
            z.extractall(target)
    else:
        with tarfile.open(archive) as t:
            t.extractall(target, filter="data")
    archive.unlink()


def speed(device: str) -> float:
    """Tokens per second on this device; 0 when it does not work or answers wrongly."""
    spec = MODELS["llmath"]
    try:
        engine.start(spec, device)
        list(engine.stream(spec, TEST, 0.0))             # the first call also warms the device up
        start = time.perf_counter()
        *pieces, (_, end) = engine.stream(spec, TEST, 0.0)
        text = "".join(piece for _, piece in pieces)
        return end["output_tokens"] / (time.perf_counter() - start) if "84" in text else 0.0
    except (engine.EngineError, httpx.HTTPError) as exc:
        print(f"  {device}: {exc}")
        return 0.0
    finally:
        engine.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="LLMath'in gömülü modelini hazırlar")
    parser.add_argument("--gguf", type=Path, help="indirmek yerine bu model dosyasını kullan")
    parser.add_argument("--dene", action="store_true", help="indirme yapma, yalnız dene ve aygıt seç")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    engine.RUNTIME.mkdir(parents=True, exist_ok=True)
    if not args.dene:
        print("[1/2] Çalıştırıcı (llama.cpp) ve model", flush=True)
        get_runtime()
        add_windows_libraries(engine.server_path().parent)
        target = engine.model_path(MODELS["llmath"])
        if args.gguf:
            shutil.copy2(args.gguf, target)
        else:
            card = json.loads(MODEL_CARD.read_text(encoding="utf-8"))
            fetch(card["parts"], target, card["sha256"])
        print("[2/2] Deneme", flush=True)
    settings = engine.RUNTIME / "ayar.json"
    settings.unlink(missing_ok=True)
    results = {device: round(speed(device), 1) for device in ("auto", "cpu")}
    best = max(results, key=results.get)
    if not results[best]:
        raise SystemExit("Model bu bilgisayarda çalışmadı; ayrıntı: runtime/motor.log")
    settings.write_text(json.dumps({"device": best, "hiz": results}), encoding="utf-8")
    print(f"Hazır. Hız: ekran kartı/otomatik {results['auto']}, işlemci {results['cpu']} token/sn; seçilen: {best}")


if __name__ == "__main__":
    main()
