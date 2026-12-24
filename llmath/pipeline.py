"""LLMath's own solver: two independent methods, checks without a model, and a trust label.

1. guard     the question's Turkish numbers are rewritten for the program method (llmath.guard)
2. cot       the model solves the question step by step
3. pot       the model writes a program; a decimal it still split at the comma is put back together, a variable
             named after a Python keyword (elif) is renamed, the program runs in the sandbox, and a failing one
             goes back once or twice
4. check     the arithmetic of the step-by-step solution is recomputed (llmath.stepcheck)
5. deep      only when 2 and 3 disagree: the same model solves the question once more in thinking mode
6. decision  "guvenilir" when two methods reached the same answer, otherwise "supheli"

No answer key is involved: the label says how far the methods agree, not that the answer is right.
solve_events() yields every stage as it happens, so the interface can show a live solution and the
evaluation script (scripts/evaluate_pipeline.py) can run the same code on a question set.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from .cascade import answers_agree
from .config import MODELS, REASONING, ModelSpec
from .extract import extract_answer, extract_code
from .guard import protect_numbers, repair_names, repair_split, split_numbers
from .llm import LLMResponse, stream_chat
from .prompts import build_messages, fix_feedback
from .refine import pot_problem
from .sandbox import run_code, tidy_traceback
from .solver import program_answer
from .stepcheck import check_solution

TRUSTED, DOUBTFUL = "guvenilir", "supheli"
Stream = Callable[[ModelSpec, list[dict[str, str]]], Iterator[tuple[str, "str | LLMResponse"]]]


@dataclass
class Method:
    name: str                       # cot | pot | deep
    answer: str | None
    text: str = ""
    code: str | None = None
    stdout: str | None = None
    error: str | None = None
    rounds: int = 0                 # how often a failing program was sent back
    repaired: list[str] = field(default_factory=list)   # decimals put back together in the program
    renamed: list[str] = field(default_factory=list)    # variables that were Python keywords (elif)
    cut: bool = False               # the output hit the token limit
    seconds: float = 0.0


@dataclass
class Outcome:
    answer: str | None
    label: str
    reason: str
    votes: list[str] = field(default_factory=list)      # the methods that reached the answer
    methods: dict[str, Method] = field(default_factory=dict)
    changes: list[dict] = field(default_factory=list)   # rewritten numbers
    split: list[str] = field(default_factory=list)      # decimals the program split at the comma
    checks: list[dict] = field(default_factory=list)    # recomputed equalities
    seconds: float = 0.0


def deep_spec(spec: ModelSpec) -> ModelSpec | None:
    """The same model in thinking mode, when it has one and is not already thinking."""
    if spec.think is not False:
        return None
    twin = next((m for m in MODELS.values() if m.model == spec.model and m.think), None)
    return twin or dataclasses.replace(spec, key=f"{spec.key}-think", think=True, **REASONING)


def _call(spec: ModelSpec, messages: list[dict[str, str]], stage: str, stream: Stream):
    """Pass a model's text on as events; the return value is the finished response."""
    for kind, piece in stream(spec, messages):
        if kind == "done":
            return piece
        yield {"type": "token", "stage": stage, "kind": kind, "text": piece}


def _program(question: str, spec: ModelSpec, lang: str, stream: Stream, max_rounds: int, original: str | None = None):
    """The program method with execution feedback; the return value is its Method.

    With the original Turkish question, decimals the program split at the comma are repaired before it runs.
    """
    messages = build_messages(question, "pot", lang)
    method = Method("pot", None)
    for attempt in range(max_rounds + 1):
        response = yield from _call(spec, messages, "pot", stream)
        method.text, method.seconds = response.text, method.seconds + response.latency_ms / 1000
        method.cut, method.rounds = response.finish_reason == "length", attempt
        method.code = extract_code(response.text)
        if method.code is None:
            method.answer, how, method.stdout, method.error = None, "no_code", None, "Model program yazmadı."
        else:
            method.code, method.renamed = repair_names(method.code)
            if original:
                method.code, method.repaired = repair_split(original, method.code)
            yield {"type": "run", "stage": "pot", "code": method.code}
            result = run_code(method.code)
            method.answer, how = program_answer(result)
            method.stdout, method.error = result.stdout, tidy_traceback(result.stderr) or None
        problem = pot_problem(how, method.answer, method.error)
        if problem is None:
            break
        if attempt < max_rounds:
            yield {"type": "retry", "stage": "pot", "round": attempt + 1, "error": method.error or "çıktı yok"}
            messages += [{"role": "assistant", "content": response.text},
                         {"role": "user", "content": fix_feedback(*problem, lang)}]
    return method


def _reasoned(question: str, spec: ModelSpec, stage: str, lang: str, stream: Stream):
    response = yield from _call(spec, build_messages(question, "cot", lang), stage, stream)
    return Method(stage, extract_answer(response.text).answer, response.text,
                  cut=response.finish_reason == "length", seconds=response.latency_ms / 1000)


def solve_events(question: str, spec: ModelSpec, lang: str = "tr", guard: bool = True, deep: bool = True,
                 max_rounds: int = 2, stream: Stream = stream_chat) -> Iterator[dict]:
    """Solve one question; the last event is {"type": "result", "outcome": Outcome}. LLMError propagates."""
    protected, changes = protect_numbers(question, lang) if guard else (question, [])
    outcome = Outcome(None, DOUBTFUL, "", changes=[dataclasses.asdict(c) for c in changes])
    yield {"type": "stage", "stage": "guard", "state": "done", "on": guard, "changes": outcome.changes}

    yield {"type": "stage", "stage": "cot", "state": "start"}
    cot = yield from _reasoned(question, spec, "cot", lang, stream)
    outcome.methods["cot"] = cot
    yield {"type": "stage", "stage": "cot", "state": "done", "answer": cot.answer, "seconds": round(cot.seconds, 1),
           "cut": cot.cut}

    yield {"type": "stage", "stage": "pot", "state": "start"}
    pot = yield from _program(protected, spec, lang, stream, max_rounds, question if guard and lang == "tr" else None)
    outcome.methods["pot"], outcome.split = pot, split_numbers(question, pot.code) if lang == "tr" else []
    yield {"type": "stage", "stage": "pot", "state": "done", "answer": pot.answer, "code": pot.code,
           "stdout": pot.stdout, "error": pot.error if pot.answer is None else None, "rounds": pot.rounds,
           "split": outcome.split, "repaired": pot.repaired, "seconds": round(pot.seconds, 1), "cut": pot.cut}

    agreed = answers_agree(cot.answer, pot.answer)
    final = cot
    if agreed:
        outcome.votes, outcome.label = ["cot", "pot"], TRUSTED
        outcome.reason = "İki bağımsız yöntem aynı sonuca ulaştı."
    else:
        thinker = deep_spec(spec) if deep else None
        if thinker is not None:
            yield {"type": "stage", "stage": "deep", "state": "start"}
            third = yield from _reasoned(question, thinker, "deep", lang, stream)
            outcome.methods["deep"] = third
            yield {"type": "stage", "stage": "deep", "state": "done", "answer": third.answer,
                   "seconds": round(third.seconds, 1), "cut": third.cut}
            outcome.votes = ["deep"] + [m.name for m in (cot, pot) if answers_agree(third.answer, m.answer)]
            final = third if third.answer is not None else cot
            if third.answer is None:
                outcome.votes = ["cot"] if cot.answer is not None else []
            if len(outcome.votes) > 1:
                outcome.label = TRUSTED
                other = "adım adım çözümle" if "cot" in outcome.votes else "programla"
                outcome.reason = f"İlk iki yöntem ayrıştı; derin düşünme {other} aynı sonuca ulaştı."
            else:
                outcome.reason = "Yöntemler farklı sonuçlara ulaştı. Cevabı kontrol etmeden kullanmayın."
        else:
            outcome.votes = ["cot"] if cot.answer is not None else []
            outcome.reason = "İki yöntem farklı sonuçlara ulaştı. Cevabı kontrol etmeden kullanmayın."
        if final.answer is None:
            final = pot
            outcome.votes = ["pot"] if pot.answer is not None else []
    outcome.answer = final.answer
    if outcome.answer is None:
        outcome.label, outcome.reason = DOUBTFUL, "Model bir sonuca ulaşamadı."

    shown = final if final.name != "pot" else cot
    outcome.checks = [dataclasses.asdict(c) for c in check_solution(shown.text, lang)]
    wrong = sum(not c["ok"] for c in outcome.checks)
    yield {"type": "stage", "stage": "check", "state": "done", "of": shown.name, "checks": outcome.checks,
           "wrong": wrong}
    if wrong:
        outcome.reason += (f" Çözümde yazılan {wrong} hesap yeniden yapıldığında tutmadı; adımlara dikkat edin.")
    outcome.seconds = round(sum(m.seconds for m in outcome.methods.values()), 1)
    yield {"type": "result", "outcome": dataclasses.asdict(outcome)}


def solve_question(question: str, spec: ModelSpec, **options) -> dict:
    """The outcome alone, for scripts and tests."""
    result = {}
    for event in solve_events(question, spec, **options):
        if event["type"] == "result":
            result = event["outcome"]
    return result


def program_events(question: str, spec: ModelSpec, lang: str = "tr", guard: bool = True,
                   stream: Stream = stream_chat) -> Iterator[dict]:
    """The program method alone, with or without the number guard, for showing the decimal-comma trap."""
    protected, changes = protect_numbers(question, lang) if guard else (question, [])
    yield {"type": "stage", "stage": "guard", "state": "done", "on": guard, "question": protected,
           "changes": [dataclasses.asdict(c) for c in changes]}
    method = yield from _program(protected, spec, lang, stream, 0, question if guard and lang == "tr" else None)
    yield {"type": "result", "outcome": {**dataclasses.asdict(method),
                                         "split": split_numbers(question, method.code) if lang == "tr" else []}}
