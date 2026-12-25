"""Endpoints of the LLMath web app (web/): live solving, the decimal-comma trap, practice questions.

Live answers are streamed as NDJSON, one event per line (see llmath.pipeline.solve_events). Solving uses
one model on one GPU, so requests take turns; a waiting request is told so.
"""

from __future__ import annotations

import json
import os
import random
import socket
import threading
import zlib
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from llmath.attempt import check_attempt, same_answer
from llmath.config import MODELS, ModelSpec
from llmath.llm import LLMError
from llmath.pipeline import program_events, solve_events
from llmath.service import available_models, model_status
from llmath.templates import TEMPLATES, gold_and_type
from llmath.verify import verify

router = APIRouter(prefix="/app", tags=["uygulama"])
_turn = threading.Lock()
# Models offered for solving; the built-in one, trained in this project, comes first. Thinking variants are used by the pipeline itself.
SOLVERS = ("llmath", "qwen3-8b", "llmath-8b", "llmath-4b", "llmath-1.7b", "llama3.1-8b")
MAX_QUESTION = 4000


class SolveBody(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_QUESTION)
    model: str | None = None
    lang: str = Field(default="tr", pattern="^(tr|en)$")
    guard: bool = True
    deep: bool = True


class Attempt(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_QUESTION)
    reference: str | None = Field(default=None, max_length=300)     # LLMath's answer, once it has one


class PracticeAnswer(BaseModel):
    id: str = Field(max_length=80)
    answer: str = Field(min_length=1, max_length=200)


def phone_address() -> str | None:
    """Address for a phone on the same network, only when the app was started for it (baslat.bat telefon)."""
    port = os.getenv("LLMATH_PHONE_PORT")
    if not port:
        return None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))      # sends nothing; only asks which local address would be used
            return f"http://{probe.getsockname()[0]}:{port}"
        except OSError:
            return None


def visitor_may_open(host: str | None, path: str) -> bool:
    """Other devices get the web app only: no labelling, no stored runs, no API documentation."""
    if host in ("127.0.0.1", "::1", "testclient"):
        return True
    return path == "/" or path.startswith(("/app/", "/data/", "/vendor/")) or path in ("/app.js", "/app.css", "/index.html")


def pick(key: str | None) -> ModelSpec:
    """The requested model, or the first solver that is ready."""
    keys = [key] if key else list(SOLVERS)
    reason = "model bulunamadı"
    for name in keys:
        spec = MODELS.get(name)
        if spec is None:
            raise HTTPException(404, f"bilinmeyen model: {name}")
        ok, reason = model_status(spec)
        if ok:
            return spec
    raise HTTPException(409, f"Canlı çözüm için yerel model hazır değil: {reason}")


def _lines(events: Iterator[dict]) -> Iterator[str]:
    def line(event: dict) -> str:
        return json.dumps(event, ensure_ascii=False) + "\n"
    if not _turn.acquire(blocking=False):
        yield line({"type": "queue"})
        _turn.acquire()
    try:
        yield from map(line, events)
    except LLMError as exc:
        yield line({"type": "error", "message": str(exc)})
    finally:
        events.close()           # a closed page also stops the model
        _turn.release()


def _stream(events: Iterator[dict]) -> StreamingResponse:
    return StreamingResponse(_lines(events), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@router.get("/status")
def status() -> dict:
    ready = {m["key"]: m for m in available_models()}
    models = [ready[key] for key in SOLVERS if key in ready]
    return {"phone": phone_address(), "live": any(m["available"] for m in models), "models": models,
            "topics": sorted({t.topic for t in TEMPLATES.values()})}


@router.post("/solve")
def solve(body: SolveBody) -> StreamingResponse:
    return _stream(solve_events(body.text.strip(), pick(body.model), body.lang, body.guard, body.deep))


@router.post("/program")
def program(body: SolveBody) -> StreamingResponse:
    """The program method alone: the same question with the guard on or off."""
    return _stream(program_events(body.text.strip(), pick(body.model), body.lang, body.guard))


@router.post("/attempt")
def attempt(body: Attempt) -> dict:
    """A student's own solution, checked line by line; needs no model."""
    result = check_attempt(body.text)
    return {**result, "agrees": same_answer(result["answer"], body.reference) if body.reference else None}


def practice_item(item_id: str) -> tuple[str, str, str, str]:
    """(text, gold, answer type, topic) of a practice question; its id is "<template>.<seed>"."""
    name, _, seed = item_id.partition(".")
    if name not in TEMPLATES or not seed.isdigit():
        raise HTTPException(404, "soru bulunamadı")
    template = TEMPLATES[name]
    text, answer = template.make(random.Random(int(seed) + zlib.crc32(name.encode())))
    return (text, *gold_and_type(answer), template.topic)


@router.get("/practice")
def practice(topic: str | None = None) -> dict:
    """A new question with a computed answer key; the key itself is not sent."""
    names = [name for name, t in TEMPLATES.items() if topic in (None, "", t.topic)]
    if not names:
        raise HTTPException(404, "bu konuda soru yok")
    item_id = f"{random.choice(names)}.{random.randrange(10**8)}"
    text, _, _, subject = practice_item(item_id)
    return {"id": item_id, "text": text, "topic": subject}


@router.post("/practice")
def practice_check(body: PracticeAnswer) -> dict:
    text, gold, answer_type, _ = practice_item(body.id)
    verdict = verify(gold, body.answer, answer_type, lang="tr", question=text)
    return {"status": verdict.status, "gold": gold, "layer": verdict.layer}
