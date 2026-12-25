"""Write the measured results the web app shows to web/data/*.json, so that it needs no database.

results.json   accuracy, trust label, error types, number-format results
answers.json   every model's answer to a sample of the questions, for the side-by-side page

Çalıştırma: python scripts/export_web_data.py
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from llmath.cascade import mcnemar_exact, wilson  # noqa: E402
from llmath.db import Annotation, Question, Response, Run, SessionLocal  # noqa: E402
from llmath.guard import repair_split, split_numbers  # noqa: E402
from llmath.sandbox import run_code, tidy_traceback  # noqa: E402
from llmath.service import recheck  # noqa: E402
from llmath.taxonomy import ERROR_TYPES, UNDETERMINED, read_label, run_status  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.verify import Verdict, verify  # noqa: E402
from scripts.compare_training import PAIRS, hard, is_number_item, load, share as counted  # noqa: E402

OUT = ROOT / "web" / "data"
NAMES = {"gemini-flash-lite": "Gemini 3.5 Flash-Lite", "qwen3-8b-think": "Qwen3 8B (düşünen)", "qwen3-8b": "Qwen3 8B",
         "phi4-mini-reasoning": "Phi-4-mini 3.8B", "deepseek-r1-8b": "DeepSeek-R1 8B", "llama3.1-8b": "Llama 3.1 8B"}
SETS = {"P1": "Günlük hayat problemleri", "P2": "Yarışma soruları", "P3": "Şablon soruları"}
# Gemini may not label its own errors; those come from the local model, with the last codebook it was run with
JUDGES = ("llm:gemini-flash-lite/j0.6", "llm:qwen3-8b-think/j0.6", "llm:qwen3-8b-think/j0.5")


def share(values: list[bool]) -> dict:
    low, high = wilson(sum(values), len(values))
    return {"k": sum(values), "n": len(values), "low": round(100 * low, 1), "high": round(100 * high, 1)}


def rows_of(session, name: str) -> list[tuple[Response, Verdict, Question]]:
    """A run's answers with the verdict of the current verifier (the stored verdicts are not changed)."""
    run = session.scalars(select(Run).where(Run.name == name)).first()
    if run is None:
        return []
    pairs = session.execute(select(Response, Question).join(Question, Question.id == Response.question_id)
                            .where(Response.run_id == run.id, Response.error.is_(None))).all()
    return [(r, recheck(r, q), q) for r, q in pairs]


def accuracy(rows) -> list[dict]:
    """Per model and method on the pairs that exist in both languages, plus all questions."""
    out = []
    ok = {(r.model_key, r.strategy, q.id): v.status == "correct" for r, v, q in rows}
    questions = {q.id: q for _, _, q in rows}
    pairs = defaultdict(dict)
    for q in questions.values():
        if q.pair_id:
            pairs[q.pair_id][q.lang] = q.id
    for model, name in NAMES.items():
        for strategy in ("cot", "pot"):
            mine = [v for (m, s, _), v in ok.items() if (m, s) == (model, strategy)]
            if not mine:
                continue
            both = [(ok[(model, strategy, p["tr"])], ok[(model, strategy, p["en"])]) for p in pairs.values()
                    if len(p) == 2 and all((model, strategy, i) in ok for i in p.values())]
            tr, en = [a for a, _ in both], [b for _, b in both]
            out.append({"model": model, "name": name, "method": strategy, "all": share(mine), "tr": share(tr),
                        "en": share(en), "p": round(mcnemar_exact(tr, en)[2], 4)})
    return out


def errors(session, rows) -> dict:
    """Error types of the wrong answers, per model; cut outputs without a visible error are "belirlenemedi"."""
    wrong = {r.id: (r, q) for r, v, q in rows if v.status != "correct"}
    labels: dict[int, tuple[int, Annotation]] = {}
    for a in session.scalars(select(Annotation).where(Annotation.annotator.in_(JUDGES))):
        rank = JUDGES.index(a.annotator)
        if a.response_id in wrong and rank < labels.get(a.response_id, (99, None))[0]:
            labels[a.response_id] = (rank, a)
    by_model, by_lang, status = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    for rid, (r, q) in wrong.items():
        status[r.model_key][run_status(r.finish_reason, r.exec_error)] += 1
        if rid in labels:
            a = labels[rid][1]
            code = read_label(a.error_type, a.newman_stage, a.error_subtype, a.local_notation).error_type
        elif not (r.raw_output or r.code):
            code = UNDETERMINED                    # the thinking filled the output; nothing to read
        else:
            code = "etiketsiz"
        by_model[r.model_key][code] += 1
        if q.pair_id:
            by_lang[q.lang][code] += 1
    return {"types": {c: {"name": t.name, "definition": t.definition, "example": t.example}
                      for c, t in ERROR_TYPES.items()},
            "models": [{"model": m, "name": NAMES[m], "wrong": sum(by_model[m].values()), "types": dict(by_model[m]),
                        "status": dict(status[m])} for m in NAMES],
            "langs": {k: dict(v) for k, v in by_lang.items()},
            "judges": dict(Counter(a.annotator for _, a in labels.values()))}


def system(session) -> dict | None:
    """LLMath's own run: one method against the whole pipeline, and what the trust label is worth."""
    done = defaultdict(dict)
    for r, v, q in rows_of(session, "sistem-1"):
        done[q.id][r.strategy] = (r, v.status == "correct", q)
    done = {k: v for k, v in done.items() if "sistem" in v}
    if not done:
        return None
    def group(items: list[dict]) -> dict:
        info = [json.loads(v["sistem"][0].raw_output) for v in items]
        final, cot = [v["sistem"][1] for v in items], [v["cot"][1] for v in items]
        worse, better, p = mcnemar_exact(cot, final)
        trusted = [i["label"] == "guvenilir" for i in info]
        return {"cot": share(cot), "pot": share([v["pot"][1] for v in items]), "system": share(final),
                "trusted": share([f for f, t in zip(final, trusted) if t]),
                "doubtful": share([f for f, t in zip(final, trusted) if not t]),
                "better": better, "worse": worse, "p": p, "deep": sum("deep" in v for v in items),
                "seconds": round(sum(i["seconds"] for i in info) / len(info), 1)}
    items = list(done.values())
    return {"all": group(items), "sets": {s: group([v for v in items if v["cot"][2].subset == s]) for s in SETS
                                          if any(v["cot"][2].subset == s for v in items)}}


def number_run(session) -> str:
    """The latest number test; the second one also repairs split decimals in the program."""
    return "sistem-sayi-2" if len(rows_of(session, "sistem-sayi-2")) >= 85 * 3 else "sistem-sayi-1"


def program_side(row, repair: bool) -> dict:
    """One stored program for the trap page. With the guard on, a decimal it split is put back together and the
    program runs again, exactly as the pipeline does (the first number test was run before that step existed)."""
    r, v, q = row
    side = {"code": r.code, "answer": r.extracted_answer, "ok": v.status == "correct"}
    if repair and r.code:
        code, repaired = repair_split(q.text, r.code)
        if repaired:
            answer, _ = program_answer(run_code(code))
            side = {"code": code, "answer": answer, "repaired": repaired,
                    "ok": verify(q.gold, answer, q.answer_type, lang="tr", question=q.text).status == "correct"}
    return {**side, "split": split_numbers(q.text, side["code"])}


def numbers(session) -> dict:
    """The decimal-comma trap: Turkish programs of the two number sets, before and after the guard."""
    out = {}
    for key, runs in {"before": ("numfmt-1", "numfmt-kumas-1"), "after": (number_run(session),)}.items():
        rows = [(r, v, q) for name in runs for r, v, q in rows_of(session, name)
                if (r.model_key, r.strategy, q.lang) == ("qwen3-8b", "pot", "tr")]
        if rows:
            sides = [program_side(row, repair=key == "after") for row in rows]
            out[key] = {"correct": share([s["ok"] for s in sides]), "split": share([bool(s["split"]) for s in sides])}
    return out


def traps(session, count: int = 8) -> list[dict]:
    """Questions where the plain program split a Turkish decimal, next to the program written with the guard."""
    def programs(names) -> dict:
        return {q.id: (r, v, q) for name in names for r, v, q in rows_of(session, name)
                if (r.model_key, r.strategy, q.lang) == ("qwen3-8b", "pot", "tr")}
    before, after = programs(("numfmt-1", "numfmt-kumas-1")), programs((number_run(session),))
    chosen, used = [], Counter()
    for qid in sorted(before):
        row = before[qid]
        kind = qid.split("-")[1]
        if qid in after and row[1].status != "correct" and split_numbers(row[2].text, row[0].code) and used[kind] < 4:
            used[kind] += 1
            chosen.append({"id": qid, "text": row[2].text, "gold": row[2].gold, "off": program_side(row, False), "on": program_side(after[qid], True)})
    return sorted(chosen, key=lambda t: not t["on"]["ok"])[:count]     # what the guard does not solve comes last


def stages(session, runs: tuple[str, ...], model: str) -> dict[str, dict[str, bool]]:
    """Stage of the pipeline → question → right or wrong, for one model."""
    out = defaultdict(dict)
    for (stage, qid), row in load(session, runs, model).items():
        out[stage][qid] = row[1]
    return out


def own_model(session) -> dict | None:
    """What the pipeline adds to each model size, and what training adds to the two small ones."""
    main, number = ({p.before: stages(session, p.flow_runs(p.before)[i], p.before) for p in PAIRS if p.before.startswith("qwen3")}
                    for i in (0, 1))
    trained = [p for p in PAIRS if p.after != "llmath-8b"]
    for p in trained:
        for i, side in enumerate((main, number)):
            side[p.after] = stages(session, p.flow_runs(p.after)[i], p.after)
    if any(len(side[m].get("sistem", {})) != n for side, n in ((main, 300), (number, 85)) for m in side if m in main):
        return None                                                          # a half-finished measurement is not shown
    split = {}
    for p in trained:
        for model, runs in ((p.before, p.old_runs), (p.after, ("egitim-1",))):
            split[model] = {qid: bool(split_numbers(q.text, r.code)) for (strategy, qid), (r, _, q) in load(session, runs, model).items()
                            if strategy == "pot" and is_number_item(q)}
    held = {m: hard(m) for m in split}
    def measure(name: str, sides: dict, less: bool = False) -> dict:
        cells = []
        for model in COLUMNS:
            values, first = sides[model], sides[COLUMNS[model]]
            ids = sorted(values.keys() & first.keys())
            p = mcnemar_exact([first[i] for i in ids], [values[i] for i in ids])[2] if model != COLUMNS[model] else None
            cells.append({**counted([values[i] for i in ids]), "p": p and round(p, 4)})
        return {"name": name, "cells": cells, "less": less}
    COLUMNS = {m: ("qwen3-1.7b" if "1.7b" in m else "qwen3-4b")
               for m in ("qwen3-1.7b", "llmath-1.7b", "qwen3-4b", "llmath-4b", "llmath-4b-zor")}
    def stage(side: dict, name: str) -> dict:
        return {m: side[m][name] for m in COLUMNS}
    def held_out(strategy: str) -> dict:
        return {m: {i: r[strategy] for i, r in held[m].items()} for m in COLUMNS}
    sizes = []
    for label, model in (("1.7B", "qwen3-1.7b"), ("4B", "qwen3-4b"), ("8B", "qwen3-8b")):
        ids = sorted(main[model]["sistem"])
        one, all_ = ([main[model][k][i] for i in ids] for k in ("cot", "sistem"))
        sizes.append({"name": f"Qwen3 {label}", "one": counted(one), "system": counted(all_), "p": round(mcnemar_exact(one, all_)[2], 4)})
    return {"sizes": sizes, "rows": [
        measure("300 soru, LLMath'in bütün akışı", stage(main, "sistem")),
        measure("300 soru, yalnız adım adım", stage(main, "cot")),
        measure("Ondalık sayılı 85 soru, bütün akış", stage(number, "sistem")),
        measure("Ondalık sayılı 85 soru, yalnız adım adım", stage(number, "cot")),
        measure("Ayrılan 165 zor soru, adım adım", held_out("cot")),
        measure("Ayrılan 165 zor soru, program", held_out("pot")),
        measure("Sayıyı virgülden bölen program (85 soruda)", split, less=True)]}


def answers(rows, per_set: int = 14) -> dict:
    """A fixed sample of questions with every model's answer; questions the models disagree on come first."""
    cells, texts = defaultdict(dict), {}
    for r, v, q in rows:
        key = q.pair_id or q.id
        texts.setdefault(key, {"set": q.subset, "gold": q.gold, "text": {}})["text"][q.lang] = q.text
        body = r.code if r.strategy == "pot" and r.code else (r.raw_output or "")
        cells[key][f"{r.model_key}|{r.strategy}|{q.lang}"] = {
            "a": r.extracted_answer, "ok": v.status == "correct", "t": body[:6000],
            "o": (r.exec_stdout or "")[:300] or None,
            "e": tidy_traceback(r.exec_error)[-400:] if r.exec_error else None,
            "cut": r.finish_reason == "length"}
    rng, chosen = random.Random(2026), []
    for subset in SETS:
        keys = sorted(k for k, t in texts.items() if t["set"] == subset)
        rng.shuffle(keys)
        def spread(key: str) -> float:
            values = [c["ok"] for c in cells[key].values()]
            return abs(sum(values) / len(values) - 0.6)
        chosen += sorted(keys, key=spread)[:per_set]
    return {"models": NAMES, "sets": SETS, "questions": [{"id": k, **texts[k], "cells": cells[k]} for k in chosen]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as session:
        rows = rows_of(session, "main-2")
        results = {"answers": len(rows), "questions": len({q.id for _, _, q in rows}), "accuracy": accuracy(rows),
                   "errors": errors(session, rows), "system": system(session), "numbers": numbers(session),
                   "own": own_model(session)}
        shown = [("results", results), ("answers", answers(rows))]
        if trap := traps(session):
            shown.append(("traps", trap))
        for name, data in shown:
            text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            if "Users\\" in text or "AppData" in text:
                sys.exit(f"{name}.json yerel bir dosya yolu içeriyor; yazılmadı")
            (OUT / f"{name}.json").write_text(text, encoding="utf-8")
            print(f"web/data/{name}.json  {len(text) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
