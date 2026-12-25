"""The built-in engine: LLMath's own small model, run by llama.cpp without Ollama or any installation.

The model is one compressed GGUF file and the runtime a small official llama.cpp build; llmath.get_model puts
both under runtime/. The server starts with the first question, listens on this computer only and stops with
the app. The same code runs on Windows, macOS (Metal) and Linux.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx

from .config import ROOT, ModelSpec

RUNTIME = Path(os.getenv("LLMATH_RUNTIME", ROOT / "runtime"))
SERVER = "llama-server.exe" if sys.platform == "win32" else "llama-server"
START_SECONDS = 180          # a slow disk needs time for the first read
_lock = threading.Lock()
_process: subprocess.Popen | None = None
_url = _model = ""
_job = None                  # Windows job object that holds the server


class EngineError(RuntimeError):
    pass


def server_path() -> Path | None:
    return next(iter(sorted((RUNTIME / "llama").rglob(SERVER))), None)


def model_path(spec: ModelSpec) -> Path:
    return RUNTIME / spec.model


def engine_status(spec: ModelSpec) -> tuple[bool, str]:
    if server_path() is None or not model_path(spec).exists():
        return False, "gömülü model indirilmemiş: python -m llmath.get_model"
    return True, ""


def prompt_text(messages: list[dict[str, str]], think: bool | None) -> str:
    """Qwen3's chat format exactly as in Ollama's template, which the training data was built with."""
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    parts = []
    for i, message in enumerate(messages):
        content = message["content"]
        if message["role"] == "system":
            content = "\n" + content
        elif i == last_user and think is not None:
            content += " /think" if think else " /no_think"
        parts.append(f"<|im_start|>{message['role']}\n{content}<|im_end|>\n")
    return "".join(parts) + "<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if think is False else "")


def split_thinking(pieces: Iterator[str]) -> Iterator[tuple[str, str]]:
    """("thinking" | "text", piece) for a reply that may open with a <think> block; tags may arrive in halves."""
    kind, held, tag = "start", "", "<think>"
    for piece in pieces:
        held += piece
        if kind == "start":
            if tag.startswith(held.lstrip()[:len(tag)]) and len(held.lstrip()) < len(tag):
                continue
            opened = held.lstrip().startswith(tag)
            kind, held = ("thinking", held.lstrip()[len(tag):]) if opened else ("text", held)
        if kind == "thinking":
            before, end, after = held.partition("</think>")
            if end:
                if before:
                    yield "thinking", before
                kind, held = "gap", after            # blank lines between the thinking and the reply
            else:
                keep = next((n for n in range(7, 0, -1) if held.endswith("</think>"[:n])), 0)
                ready, held = held[:len(held) - keep], held[len(held) - keep:]
                if ready:
                    yield "thinking", ready
                continue
        if kind == "gap":
            held = held.lstrip()
            kind = "text" if held else "gap"
        if held:
            yield "text", held
            held = ""
    if held:
        yield "thinking" if kind == "thinking" else "text", held


def end_with_app(process: subprocess.Popen) -> None:
    """Windows: the server ends with this process even when it is killed, instead of keeping the card's memory."""
    global _job
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class Limits(ctypes.Structure):          # JOBOBJECT_EXTENDED_LIMIT_INFORMATION; only LimitFlags is used
        _fields_ = [("times", ctypes.c_int64 * 2), ("LimitFlags", wintypes.DWORD), ("sizes", ctypes.c_size_t * 2),
                    ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t), ("classes", wintypes.DWORD * 2),
                    ("io", ctypes.c_uint64 * 6), ("memory", ctypes.c_size_t * 4)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    if _job is None:
        _job = kernel.CreateJobObjectW(None, None)
        limits = Limits(LimitFlags=0x2000)                      # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel.SetInformationJobObject(_job, 9, ctypes.byref(limits), ctypes.sizeof(limits))
    kernel.AssignProcessToJobObject(_job, int(process._handle))


def stop() -> None:
    global _process
    if _process is not None and _process.poll() is None:
        _process.terminate()
        try:
            _process.wait(10)
        except subprocess.TimeoutExpired:
            _process.kill()
    _process = None


atexit.register(stop)


def start(spec: ModelSpec, device: str | None = None) -> str:
    """Address of the running server; started, or restarted for another model, when needed."""
    global _process, _url, _model
    with _lock:
        if _process is not None and _process.poll() is None and _model == spec.model and device is None:
            return _url
        stop()
        ok, reason = engine_status(spec)
        if not ok:
            raise EngineError(reason)
        settings = RUNTIME / "ayar.json"             # written by get_model after a speed test on this computer
        if device is None and settings.exists():
            device = json.loads(settings.read_text(encoding="utf-8")).get("device")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        server = server_path()
        command = [str(server), "-m", str(model_path(spec)), "--host", "127.0.0.1", "--port", str(port),
                   "-c", str(spec.num_ctx), "-np", "1", "--no-ui", "--offline"]
        if device == "cpu":
            command += ["--device", "none", "-ngl", "0"]
        with open(RUNTIME / "motor.log", "w", encoding="utf-8") as log:
            _process = subprocess.Popen(command, cwd=server.parent, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        end_with_app(_process)
        _url, _model = f"http://127.0.0.1:{port}", spec.model
        deadline = time.monotonic() + START_SECONDS
        while time.monotonic() < deadline:
            if _process.poll() is not None:
                raise EngineError(f"gömülü model açılamadı (kod {_process.returncode}); ayrıntı: runtime/motor.log")
            try:
                if httpx.get(f"{_url}/health", timeout=2).status_code == 200:
                    return _url
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        stop()
        raise EngineError("gömülü model zamanında açılmadı; ayrıntı: runtime/motor.log")


def stream(spec: ModelSpec, messages: list[dict[str, str]], temperature: float) -> Iterator[tuple[str, str | dict]]:
    """("thinking" | "text", piece) as they are written, then ("end", token counts and finish reason)."""
    body = {"prompt": prompt_text(messages, spec.think), "stream": True, "temperature": temperature, "min_p": 0,
            "repeat_penalty": 1, "n_predict": spec.max_tokens, "stop": ["<|im_start|>", "<|im_end|>"]}
    body.update({key: getattr(spec, key) for key in ("top_p", "top_k", "seed") if getattr(spec, key) is not None})
    last: dict = {}

    def pieces(reply: httpx.Response) -> Iterator[str]:
        for line in reply.iter_lines():
            if line.startswith("data: "):
                chunk = json.loads(line[6:])
                last.update(chunk)
                if chunk.get("content"):
                    yield chunk["content"]
            elif line.startswith("error"):
                raise EngineError(line[:300])

    with httpx.stream("POST", f"{start(spec)}/completion", json=body, timeout=httpx.Timeout(900, connect=10)) as reply:
        if reply.status_code >= 400:
            raise EngineError(f"gömülü model isteği kabul etmedi ({reply.status_code}): {reply.read().decode()[:300]}")
        yield from split_thinking(pieces(reply))
    yield "end", {"input_tokens": last.get("tokens_evaluated"), "output_tokens": last.get("tokens_predicted"),
                  "finish_reason": "length" if last.get("stop_type") == "limit" else "stop"}
