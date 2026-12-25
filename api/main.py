"""LLMath REST API.

Çalıştırma: python -m uvicorn api.main:app --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from llmath import __version__
from llmath.cascade import run_cascade
from llmath.config import MODELS, PILOT_FILE, ROOT
from llmath.dataset import import_questions
from llmath.db import Question, Response, Run, SessionLocal, Verification, init_db
from llmath.service import (available_models, get_or_create_run, model_status, next_to_annotate, record,
                            save_annotation, solve_and_verify, summarize)
from llmath.taxonomy import (ERROR_TYPES, MEASUREMENT_CODES, NEWMAN_STAGES, RUN_STATUSES, STAGE_NOTE, SUBTYPES,
                             UNDETERMINED)

from .webapp import router as webapp_router
from .webapp import visitor_may_open

INTERACTIVE_RUN = "etkileşimli"


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    if PILOT_FILE.exists():
        import_questions()
    yield


app = FastAPI(title="LLMath API", version=__version__, lifespan=lifespan)


@app.middleware("http")
async def only_the_app_for_visitors(request: Request, call_next):
    if not visitor_may_open(request.client.host if request.client else None, request.url.path):
        return JSONResponse({"detail": "Bu sayfa yalnız LLMath'in çalıştığı bilgisayardan açılır."}, 403)
    response = await call_next(request)
    # the browser asks each time whether its copy is current; an updated page never runs with an old script
    response.headers.setdefault("Cache-Control", "no-cache")
    return response


class SolveRequest(BaseModel):
    model_key: str
    strategy: str = Field(default="cot", pattern="^(cot|pot)$")
    question_id: str | None = None
    text: str | None = None
    gold: str | None = None
    lang: str = "tr"


class AnnotationRequest(BaseModel):
    response_id: int
    annotator: str = Field(default="human", min_length=1, max_length=64)
    error_type: str                                            # E1–E12, Y1, Y2 or "belirlenemedi"
    error_subtype: str | None = None                           # E10a, E10b or E10c; only for E10
    local_notation: bool | None = None                         # only for E10
    newman_stage: str | None = None
    first_error_step: int | None = Field(default=None, ge=0)   # CoT step or PoT code line; 0 = unclear
    note: str | None = None


@app.get("/health")
def health() -> dict:
    return {"ok": True, "version": __version__}


@app.get("/models")
def models() -> list[dict]:
    return available_models()


@app.get("/questions")
def questions(subset: str | None = None, lang: str | None = None) -> list[dict]:
    query = select(Question).order_by(Question.subset, Question.id)
    if subset:
        query = query.where(Question.subset == subset)
    if lang:
        query = query.where(Question.lang == lang)
    with SessionLocal() as session:
        return [{"id": q.id, "subset": q.subset, "lang": q.lang, "text": q.text, "gold": q.gold,
                 "answer_type": q.answer_type, "topic": q.topic, "source": q.source}
                for q in session.scalars(query)]


@app.post("/solve")
def solve(request: SolveRequest) -> dict:
    spec = MODELS.get(request.model_key)
    if spec is None:
        raise HTTPException(404, f"bilinmeyen model: {request.model_key}")
    ok, reason = model_status(spec)
    if not ok:
        raise HTTPException(409, reason)
    with SessionLocal() as session:
        text, gold, lang, answer_type = request.text, request.gold, request.lang, None
        if request.question_id:
            question = session.get(Question, request.question_id)
            if question is None:
                raise HTTPException(404, f"bilinmeyen soru: {request.question_id}")
            text, gold, lang, answer_type = question.text, question.gold, question.lang, question.answer_type
        if not text:
            raise HTTPException(422, "soru metni ya da question_id gerekli")
        result, verdict = solve_and_verify(text, gold, spec, request.strategy, lang, answer_type)
        run = get_or_create_run(session, INTERACTIVE_RUN)
        row = record(session, run, text, request.question_id, spec, result, verdict)
        session.commit()
        response = result.response
        return {
            "response_id": row.id,
            "answer": result.answer,
            "extraction_method": result.extraction_method,
            "gold": gold,
            "verdict": verdict.__dict__ if verdict else None,
            "solution": response.text if response else None,
            "reasoning": response.reasoning if response else None,
            "code": result.code,
            "exec_stdout": result.exec_stdout,
            "exec_error": result.exec_error,
            "error": result.error,
            "input_tokens": response.input_tokens if response else None,
            "output_tokens": response.output_tokens if response else None,
            "latency_ms": response.latency_ms if response else None,
            "cost_usd": response.cost_usd if response else None,
        }


@app.get("/runs")
def runs() -> list[dict]:
    with SessionLocal() as session:
        counts = dict(session.execute(
            select(Response.run_id, func.count(Response.id)).group_by(Response.run_id)).all())
        return [{"id": r.id, "name": r.name, "created_at": r.created_at.isoformat(),
                 "responses": counts.get(r.id, 0), "config": r.config}
                for r in session.scalars(select(Run).order_by(Run.id.desc()))]


@app.get("/runs/{run_id}/summary")
def run_summary(run_id: int) -> list[dict]:
    with SessionLocal() as session:
        if session.get(Run, run_id) is None:
            raise HTTPException(404, "çalıştırma bulunamadı")
        return summarize(session, run_id)


@app.get("/runs/{run_id}/cascade")
def run_cascade_analysis(run_id: int, cheap: str, strong: str, strong_strategy: str = "cot") -> dict:
    """Agreement-gated cascade simulated on the run's stored answers (AS2)."""
    with SessionLocal() as session:
        if session.get(Run, run_id) is None:
            raise HTTPException(404, "çalıştırma bulunamadı")
        return run_cascade(session, run_id, cheap, strong, strong_strategy)


@app.get("/taxonomy")
def taxonomy() -> dict:
    return {"stages": [{"key": key, "name": name, "definition": definition}
                       for key, (name, definition) in NEWMAN_STAGES.items()],
            "stage_note": STAGE_NOTE,
            "types": [asdict(t) for t in ERROR_TYPES.values()],
            "undetermined": UNDETERMINED,
            "subtypes": {code: [{"code": sub, "name": name, "definition": definition}
                                for sub, (name, definition) in subs.items()] for code, subs in SUBTYPES.items()},
            "run_statuses": RUN_STATUSES}


@app.get("/runs/{run_id}/annotation/next")
def annotation_next(run_id: int, annotator: str = "human", model: str | None = None, skip: str = "",
                    subset: str | None = None, strategy: str | None = None, finished: bool = False) -> dict:
    """Next wrong answer to label; labels by other annotators are never returned (blind labelling)."""
    skipped = frozenset(int(part) for part in skip.split(",") if part.strip().isdigit())
    with SessionLocal() as session:
        if session.get(Run, run_id) is None:
            raise HTTPException(404, "çalıştırma bulunamadı")
        return next_to_annotate(session, run_id, annotator, model, skipped, subset, strategy, finished)


@app.post("/annotations")
def annotate(request: AnnotationRequest) -> dict:
    if request.error_type not in ERROR_TYPES and request.error_type != UNDETERMINED:
        raise HTTPException(422, f"bilinmeyen hata türü: {request.error_type}")
    if request.newman_stage is not None and request.newman_stage not in NEWMAN_STAGES:
        raise HTTPException(422, f"bilinmeyen aşama: {request.newman_stage}")
    subtypes = SUBTYPES.get(request.error_type, {})
    if request.error_subtype is not None and request.error_subtype not in subtypes:
        raise HTTPException(422, f"{request.error_type} için geçersiz alt tür: {request.error_subtype}")
    stage = None if request.error_type in MEASUREMENT_CODES else request.newman_stage   # not a model error
    local = request.local_notation if subtypes else None
    with SessionLocal() as session:
        if session.get(Response, request.response_id) is None:
            raise HTTPException(404, "yanıt bulunamadı")
        annotation = save_annotation(session, request.response_id, request.annotator, request.error_type,
                                     stage, request.first_error_step, request.note, request.error_subtype, local)
        session.commit()
        return {"id": annotation.id}


@app.get("/runs/{run_id}/responses")
def run_responses(run_id: int, status: str | None = None) -> list[dict]:
    query = (select(Response, Verification, Question)
             .join(Verification, Verification.response_id == Response.id)
             .outerjoin(Question, Question.id == Response.question_id)
             .where(Response.run_id == run_id).order_by(Response.id))
    if status:
        query = query.where(Verification.status == status)
    with SessionLocal() as session:
        return [{
            "response_id": resp.id, "question_id": resp.question_id, "subset": q.subset if q else None,
            "lang": q.lang if q else None, "model": resp.model_key, "strategy": resp.strategy,
            "question": resp.question_text, "gold": q.gold if q else None,
            "answer": resp.extracted_answer, "extraction_method": resp.extraction_method,
            "status": ver.status, "layer": ver.layer, "detail": ver.detail,
            "ambiguous_format": ver.ambiguous_format, "solution": resp.raw_output, "code": resp.code,
            "exec_error": resp.exec_error, "latency_ms": resp.latency_ms,
        } for resp, ver, q in session.execute(query)]


app.include_router(webapp_router)
# The web app itself; mounted last so that it does not hide the API routes above
app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
