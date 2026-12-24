import json

import pytest
from fastapi.testclient import TestClient

import api.webapp as webapp
from api.main import app
from llmath.config import MODELS
from llmath.llm import LLMError
from llmath.templates import TEMPLATES


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_app_and_its_files_are_served_without_hiding_the_api(client):
    assert "LLMath" in client.get("/").text
    assert client.get("/app.js").status_code == 200
    assert client.get("/health").json()["ok"] is True


def test_status_without_a_model_is_not_live(client, monkeypatch):
    monkeypatch.setattr(webapp, "available_models", lambda: [
        {"key": k, "label": k, "available": False, "reason": "Ollama çalışmıyor"} for k in webapp.SOLVERS])
    status = client.get("/app/status").json()
    assert status["live"] is False and "olasılık" in status["topics"]


def test_solve_streams_one_event_per_line_and_reports_errors(client, monkeypatch):
    monkeypatch.setattr(webapp, "pick", lambda key: MODELS["qwen3-8b"])

    def events(*args):
        yield {"type": "stage", "stage": "guard"}
        raise LLMError("model kapandı")
    monkeypatch.setattr(webapp, "solve_events", events)
    lines = [json.loads(x) for x in client.post("/app/solve", json={"text": "2+2?"}).text.splitlines()]
    assert [e["type"] for e in lines] == ["stage", "error"] and "kapandı" in lines[1]["message"]
    assert not webapp._turn.locked()                     # the next question is not blocked


def test_solve_rejects_empty_and_unknown(client):
    assert client.post("/app/solve", json={"text": ""}).status_code == 422
    assert client.post("/app/solve", json={"text": "2+2", "model": "yok"}).status_code == 404


def test_practice_does_not_send_the_key_and_checks_turkish_answers(client):
    item = client.get("/app/practice", params={"topic": "olasılık"}).json()
    assert set(item) == {"id", "text", "topic"} and item["topic"] == "olasılık"
    text, gold, _, _ = webapp.practice_item(item["id"])
    assert text == item["text"]                          # the id alone rebuilds the question
    assert client.post("/app/practice", json={"id": item["id"], "answer": gold}).json()["status"] == "correct"
    assert client.post("/app/practice", json={"id": item["id"], "answer": "-17"}).json()["status"] == "incorrect"
    assert client.get("/app/practice", params={"topic": "yok"}).status_code == 404
    assert client.post("/app/practice", json={"id": "x.1", "answer": "1"}).status_code == 404


def test_every_template_accepts_its_own_key(client):
    for name in TEMPLATES:
        _, gold, _, _ = webapp.practice_item(f"{name}.7")
        assert client.post("/app/practice", json={"id": f"{name}.7", "answer": gold}).json()["status"] == "correct", name
