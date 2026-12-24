import json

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


def test_a_damaged_download_is_refused(monkeypatch, tmp_path):
    class Reply:
        headers = {}
        def __enter__(self): return self
        def __exit__(self, *_): return False
        def raise_for_status(self): pass
        def iter_bytes(self, _): yield b"bozuk"
    monkeypatch.setattr(get_model.httpx, "stream", lambda *a, **k: Reply())
    with pytest.raises(SystemExit):
        get_model.fetch("http://x", tmp_path / "m.gguf", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_training_replies_use_exact_decimals():
    from training.train import exact_decimals
    assert exact_decimals("x = Rational(0.85) * Rational( 12.5 )") == "x = Rational('0.85') * Rational('12.5')"
    assert exact_decimals("Rational('0.85') + Rational(17, 2)") == "Rational('0.85') + Rational(17, 2)"
