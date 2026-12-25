import hashlib
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llmath import engine, get_model, llm
from llmath.config import MODELS, REASONING


def joined(pieces):
    out = {"text": "", "thinking": ""}
    for kind, piece in engine.split_thinking(iter(pieces)):
        out[kind] += piece
    return out["thinking"], out["text"]


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_thinking_is_separated_however_the_reply_is_cut(size):
    def cut(text):
        return [text[i:i + size] for i in range(0, len(text), size)]
    assert joined(cut("<think>\na < b\n</think>\n\nCevap 3")) == ("\na < b\n", "Cevap 3")
    assert joined(cut("Cevap: x < 3 ve </b>")) == ("", "Cevap: x < 3 ve </b>")
    assert joined(cut("<think>yarım kald")) == ("yarım kald", "")
    assert joined(cut("<")) == ("", "<")


def test_prompt_is_the_one_the_model_was_trained_with():
    from training.train import prompt_text
    messages = [{"role": "system", "content": "Kurallar"}, {"role": "user", "content": "2+2?"}]
    assert engine.prompt_text(messages, False) == prompt_text(messages)


def test_only_the_last_question_gets_the_switch():
    text = engine.prompt_text([{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
                               {"role": "user", "content": "C"}], True)
    assert "A<|im_end|>" in text and "C /think<|im_end|>" in text and text.endswith("<|im_start|>assistant\n")


def test_missing_model_is_reported_not_raised(monkeypatch, tmp_path):
    from llmath.service import model_status
    monkeypatch.setattr(engine, "RUNTIME", tmp_path)
    ok, reason = model_status(MODELS["llmath"])
    assert not ok and "get_model" in reason
    with pytest.raises(llm.LLMError):
        llm.chat(MODELS["llmath"], [{"role": "user", "content": "1?"}])


def test_engine_reply_becomes_a_normal_response(monkeypatch):
    def stream(spec, messages, temperature):
        yield "text", "Cevap "
        yield "text", "4"
        yield "end", {"input_tokens": 5, "output_tokens": 2, "finish_reason": "length"}
    monkeypatch.setattr(engine, "stream", stream)
    reply = llm.chat(MODELS["llmath"], [])
    assert (reply.text, reply.output_tokens, reply.finish_reason, reply.reasoning) == ("Cevap 4", 2, "length", None)


@pytest.fixture
def files(monkeypatch):
    """A small file server with two parts; it drops the connection once in the middle of each part."""
    content, dropped, asked = {"/1": b"a" * 3000, "/2": b"b" * 2000}, set(), []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            data, offset = content[self.path], int((self.headers["Range"] or "bytes=0-")[6:-1])
            asked.append((self.path, offset))
            self.send_response(206 if offset else 200)
            self.send_header("Content-Length", str(len(data) - offset))
            self.end_headers()
            half = len(data) if self.path in dropped else 1000
            dropped.add(self.path)
            self.wfile.write(data[offset:half] if half < len(data) else data[offset:])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(get_model.time, "sleep", lambda seconds: None)
    base = f"http://127.0.0.1:{server.server_port}"
    yield [{"url": base + path, "bytes": len(data)} for path, data in content.items()], b"".join(content.values()), asked
    server.shutdown()
    server.server_close()


def test_a_model_in_parts_is_joined_and_a_dropped_download_goes_on(files, tmp_path):
    parts, whole, asked = files
    get_model.fetch(parts, tmp_path / "m.gguf", hashlib.sha256(whole).hexdigest())
    assert (tmp_path / "m.gguf").read_bytes() == whole and [p.name for p in tmp_path.iterdir()] == ["m.gguf"]
    assert asked == [("/1", 0), ("/1", 1000), ("/2", 0), ("/2", 1000)]


def test_a_stopped_download_goes_on_in_the_next_run(files, tmp_path):
    parts, whole, asked = files
    with pytest.raises(SystemExit):
        get_model.fetch(parts, tmp_path / "m.gguf", hashlib.sha256(whole).hexdigest(), tries=1)
    get_model.fetch(parts, tmp_path / "m.gguf", hashlib.sha256(whole).hexdigest(), tries=2)
    assert (tmp_path / "m.gguf").read_bytes() == whole and asked[1] == ("/1", 1000)


def test_a_damaged_download_is_refused(files, tmp_path):
    with pytest.raises(SystemExit):
        get_model.fetch(files[0], tmp_path / "m.gguf", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_training_replies_use_exact_decimals():
    from training.train import exact_decimals
    assert exact_decimals("x = Rational(0.85) * Rational( 12.5 )") == "x = Rational('0.85') * Rational('12.5')"
    assert exact_decimals("Rational('0.85') + Rational(17, 2)") == "Rational('0.85') + Rational(17, 2)"


def test_published_parts_make_the_same_model_again(tmp_path):
    from scripts.publish_model import split
    source = tmp_path / "m.gguf"
    source.write_bytes(bytes(range(250)) * 10)
    paths, sha256 = split(source, tmp_path / "yayin", 1000)
    assert [p.name for p in paths] == ["m.gguf.1", "m.gguf.2", "m.gguf.3"]
    assert b"".join(p.read_bytes() for p in paths) == source.read_bytes() and sha256 == get_model.digest(source)


@pytest.mark.skipif(get_model.sys.platform != "win32", reason="yalnız Windows")
def test_microsoft_runtime_is_added_only_where_it_is_missing(monkeypatch, tmp_path):
    places, target, system = tmp_path / "venv", tmp_path / "motor", tmp_path / "Windows" / "System32"
    for folder in (places / "Scripts", target, system):
        folder.mkdir(parents=True)
    for name in get_model.WINDOWS_LIBRARIES:
        (places / "Scripts" / name).write_text("yeni")
        (system / name).write_text("var")
    monkeypatch.setattr(get_model.sys, "prefix", str(places))
    monkeypatch.setenv("SystemRoot", str(system.parent))
    assert get_model.add_windows_libraries(target) == []
    (system / "msvcp140.dll").unlink()
    assert get_model.add_windows_libraries(target) == list(get_model.WINDOWS_LIBRARIES)
    assert (target / "msvcp140.dll").read_text() == "yeni"


@pytest.mark.skipif(engine.sys.platform != "win32", reason="yalnız Windows")
def test_server_ends_when_the_app_is_killed():
    code = ("import subprocess, sys, time; from llmath import engine; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "engine.end_with_app(p); print(p.pid, flush=True); time.sleep(60)")
    app = subprocess.Popen([engine.sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    child = int(app.stdout.readline())
    app.kill()                                   # no clean-up code runs, as when the window is closed by force
    app.wait(10)
    for _ in range(50):
        found = subprocess.run(["tasklist", "/fi", f"PID eq {child}"], capture_output=True, text=True).stdout
        if str(child) not in found:
            return
        time.sleep(0.1)
    pytest.fail("çalıştırıcı arkada açık kaldı")
