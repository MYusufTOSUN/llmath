"""One call interface for local (Ollama) and cloud (LiteLLM) models."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass

import httpx

from . import engine
from .config import OLLAMA_URL, ModelSpec


@dataclass
class LLMResponse:
    text: str
    reasoning: str | None
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: int
    cost_usd: float | None
    finish_reason: str | None = None   # "length" when the output hit the token limit


class LLMError(RuntimeError):
    pass


def chat(spec: ModelSpec, messages: list[dict[str, str]], temperature: float | None = None) -> LLMResponse:
    """One model call; the sampling settings come from the model spec unless a temperature is given."""
    temperature = spec.temperature if temperature is None else temperature
    if spec.provider == "ollama":
        return _ollama_chat(spec, messages, temperature)
    if spec.provider == "litellm":
        return _litellm_chat(spec, messages, temperature)
    if spec.provider == "engine":
        *_, (_, response) = _engine_chat(spec, messages, temperature)
        return response
    raise ValueError(f"bilinmeyen sağlayıcı: {spec.provider}")


def sampling(spec: ModelSpec) -> dict:
    """The settings a model is called with, as recorded in a run's config."""
    keys = ("temperature", "top_p", "top_k", "seed", "num_ctx", "max_tokens", "think")
    return {key: getattr(spec, key) for key in keys if getattr(spec, key) is not None}


def _ollama_payload(spec: ModelSpec, messages: list[dict[str, str]], temperature: float, stream: bool) -> dict:
    options = {"temperature": temperature, "num_ctx": spec.num_ctx, "num_predict": spec.max_tokens}
    options.update({key: getattr(spec, key) for key in ("top_p", "top_k", "seed") if getattr(spec, key) is not None})
    payload: dict = {
        "model": spec.model,
        "messages": messages,
        "stream": stream,
        "options": options,
    }
    if spec.think is not None:
        payload["think"] = spec.think
    return payload


def stream_chat(spec: ModelSpec, messages: list[dict[str, str]]) -> Iterator[tuple[str, str | LLMResponse]]:
    """One model call as it is written: ("thinking", piece) and ("text", piece), then ("done", LLMResponse).

    Closing the generator closes the connection, and Ollama stops generating. Cloud models are called
    without streaming and arrive as one piece.
    """
    if spec.provider == "engine":
        yield from _engine_chat(spec, messages, spec.temperature)
        return
    if spec.provider != "ollama":
        response = chat(spec, messages)
        yield "text", response.text
        yield "done", response
        return
    text, thinking, last = [], [], {}
    start = time.perf_counter()
    try:
        with httpx.stream("POST", f"{OLLAMA_URL}/api/chat", timeout=httpx.Timeout(900, connect=10),
                          json=_ollama_payload(spec, messages, spec.temperature, stream=True)) as reply:
            if reply.status_code >= 400:
                raise LLMError(f"Ollama isteği başarısız ({reply.status_code}): {reply.read().decode()[:300]}")
            for line in reply.iter_lines():
                if not line:
                    continue
                last = json.loads(line)
                if last.get("error"):
                    if "repeat limit" in last["error"]:     # the model went round in circles: same as a cut answer
                        last = {"done_reason": "length"}
                        break
                    raise LLMError(f"Ollama hatası: {last['error']}")
                message = last.get("message") or {}
                if message.get("thinking"):
                    thinking.append(message["thinking"])
                    yield "thinking", message["thinking"]
                if message.get("content"):
                    text.append(message["content"])
                    yield "text", message["content"]
    except httpx.HTTPError as exc:
        raise LLMError(f"Ollama isteği başarısız: {exc}") from exc
    yield "done", LLMResponse(
        text="".join(text), reasoning="".join(thinking) or None, input_tokens=last.get("prompt_eval_count"),
        output_tokens=last.get("eval_count"), latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=0.0, finish_reason=last.get("done_reason"))


def _engine_chat(spec: ModelSpec, messages: list[dict[str, str]],
                 temperature: float) -> Iterator[tuple[str, str | LLMResponse]]:
    """LLMath's own model on the built-in engine; same events as stream_chat."""
    parts: dict[str, list[str]] = {"text": [], "thinking": []}
    end: dict = {}
    start = time.perf_counter()
    try:
        for kind, piece in engine.stream(spec, messages, temperature):
            if kind == "end":
                end = piece
            else:
                parts[kind].append(piece)
                yield kind, piece
    except (httpx.HTTPError, engine.EngineError) as exc:
        raise LLMError(f"Gömülü model yanıt vermedi: {exc}") from exc
    yield "done", LLMResponse(text="".join(parts["text"]), reasoning="".join(parts["thinking"]) or None,
                              latency_ms=int((time.perf_counter() - start) * 1000), cost_usd=0.0, **end)


def _ollama_chat(spec: ModelSpec, messages: list[dict[str, str]], temperature: float) -> LLMResponse:
    payload = _ollama_payload(spec, messages, temperature, stream=False)
    start = time.perf_counter()
    try:
        response = httpx.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=900)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise LLMError(f"Ollama isteği başarısız: {exc}") from exc
    data = response.json()
    message = data.get("message") or {}
    return LLMResponse(
        text=message.get("content") or "",
        reasoning=message.get("thinking") or None,
        input_tokens=data.get("prompt_eval_count"),
        output_tokens=data.get("eval_count"),
        latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=0.0,
        finish_reason=data.get("done_reason"),
    )


def _litellm_chat(spec: ModelSpec, messages: list[dict[str, str]], temperature: float) -> LLMResponse:
    import litellm  # imported lazily: slow to load and only needed for cloud models

    litellm.drop_params = True  # some models reject parameters such as temperature
    litellm.suppress_debug_info = True
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)  # per-call deprecation notices
    start = time.perf_counter()
    try:
        response = litellm.completion(
            model=spec.model, messages=messages, temperature=temperature,
            max_tokens=spec.max_tokens, num_retries=3, timeout=300,
        )
    except Exception as exc:  # LiteLLM raises provider-specific exception types
        raise LLMError(f"{spec.model} isteği başarısız: {exc}") from exc
    message = response.choices[0].message
    usage = getattr(response, "usage", None)
    try:
        cost = litellm.completion_cost(completion_response=response)
    except Exception:  # unknown pricing for very new models
        cost = None
    return LLMResponse(
        text=message.content or "",
        reasoning=getattr(message, "reasoning_content", None),
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        latency_ms=int((time.perf_counter() - start) * 1000),
        cost_usd=cost,
        finish_reason=getattr(response.choices[0], "finish_reason", None),
    )


def ollama_models() -> set[str]:
    """Names of models pulled into the local Ollama server (empty if it is down)."""
    try:
        response = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        response.raise_for_status()
    except httpx.HTTPError:
        return set()
    return {m["name"] for m in response.json().get("models", [])}
