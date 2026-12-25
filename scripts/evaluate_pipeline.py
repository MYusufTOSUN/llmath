"""Run LLMath's own solver (llmath.pipeline) on a question set and measure its trust label.

Every method's answer is stored in the run as its own row (cot, pot, deep) and the system's final answer
as strategy "sistem", whose raw_output is the outcome as JSON. The answer key is used only afterwards, by
the verifier. A stopped run resumes with the same command.

Örnek:
    python scripts/evaluate_pipeline.py --name sistem-1 --model qwen3-8b --lang tr
    python scripts/evaluate_pipeline.py --name sistem-1 --report
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from llmath.cascade import mcnemar_exact, wilson  # noqa: E402
from llmath.config import DATA_DIR, MODELS  # noqa: E402
from llmath.dataset import import_questions  # noqa: E402
from llmath.db import Question, Response, Run, SessionLocal, Verification, init_db  # noqa: E402
from llmath.guard import split_numbers  # noqa: E402
from llmath.llm import LLMError, sampling  # noqa: E402
from llmath.pipeline import TRUSTED, solve_question  # noqa: E402
from llmath.prompts import PROMPT_VERSION  # noqa: E402
from llmath.service import get_or_create_run, model_status, recheck  # noqa: E402
from llmath.verify import solution_text, verify  # noqa: E402

SYSTEM = "sistem"


def store(session, run: Run, question: Question, model: str, outcome: dict) -> str:
    """The rows of one question, written together; returns the verdict on the final answer."""
    def add(strategy: str, answer, text, code=None, stdout=None, error=None, cut=False, seconds=None) -> str:
        row = Response(run_id=run.id, question_id=question.id, question_text=question.text, model_key=model,
                       strategy=strategy, prompt_version=PROMPT_VERSION, raw_output=text, extracted_answer=answer,
                       extraction_method="pipeline", code=code, exec_stdout=stdout, exec_error=error,
                       cost_usd=0.0, latency_ms=int((seconds or 0) * 1000), finish_reason="length" if cut else "stop")
        session.add(row)
        session.flush()
        v = verify(question.gold, answer, question.answer_type, solution=solution_text(text, stdout),
                   lang=question.lang, question=question.text)
        session.add(Verification(response_id=row.id, status=v.status, layer=v.layer, detail=v.detail,
                                 ambiguous_format=v.ambiguous_format, normalized=v.normalized,
                                 number_rule=v.number_rule, reading_sensitive=v.reading_sensitive))
        return v.status

    status = {name: add(name, m["answer"], m["text"], m["code"], m["stdout"], m["error"], m["cut"], m["seconds"])
              for name, m in outcome["methods"].items()}
    source = outcome["votes"][0] if outcome["votes"] else "cot"
    summary = {k: outcome[k] for k in ("answer", "label", "reason", "votes", "changes", "split", "checks", "seconds")}
    summary["repaired"] = outcome["methods"]["pot"]["repaired"]
    summary["renamed"] = outcome["methods"]["pot"]["renamed"]
    add(SYSTEM, outcome["answer"], json.dumps(summary, ensure_ascii=False), seconds=outcome["seconds"])
    return status.get(source, "unparsed")


def report(session, run: Run) -> str:
    rows = [(r, recheck(r, q), q) for r, q in session.execute(
        select(Response, Question).join(Question, Question.id == Response.question_id)
        .where(Response.run_id == run.id)).all()]
    by_question: dict[tuple, dict] = {}
    for r, v, q in rows:
        by_question.setdefault((r.model_key, q.id), {"q": q})[r.strategy] = (r, v.status == "correct")
    def cell(values: list[bool]) -> str:
        if not values:
            return "—"
        low, high = wilson(sum(values), len(values))
        return f"{sum(values)}/{len(values)} (%{100 * sum(values) / len(values):.1f}; GA %{100 * low:.0f}–{100 * high:.0f})"
    lines = [f"# Sistem ölçümü: {run.name}", "",
             "| Model | Alt küme | Tek yöntem (adım adım) | Yalnız program | LLMath | Güvenilir dediği | Şüpheli dediği "
             "| Düzelen / bozulan (p) | Ort. süre |", "| --- |" + " --- |" * 8]
    done = {k: v for k, v in by_question.items() if SYSTEM in v}
    for model in sorted({k[0] for k in done}):
        mine = [v for k, v in done.items() if k[0] == model]
        groups = [("Hepsi", mine)] + [(s, [v for v in mine if v["q"].subset == s])
                                      for s in sorted({v["q"].subset for v in mine})]
        for name, items in groups:
            label = [json.loads(v[SYSTEM][0].raw_output)["label"] == TRUSTED for v in items]
            cot, pot, final = ([v[s][1] for v in items] for s in ("cot", "pot", SYSTEM))
            worse, better, p = mcnemar_exact(cot, final)
            seconds = sum(v[SYSTEM][0].latency_ms for v in items) / len(items) / 1000
            lines.append(f"| {model} | {name} | {cell(cot)} | {cell(pot)} | {cell(final)} "
                         f"| {cell([f for f, t in zip(final, label) if t])} | {cell([f for f, t in zip(final, label) if not t])} "
                         f"| {better} / {worse} (p = {p:.4f}) | {seconds:.1f} sn |")
        split = Counter(bool(split_numbers(v["q"].text, v["pot"][0].code)) for v in mine if v["q"].lang == "tr")
        repaired = sum(bool(json.loads(v[SYSTEM][0].raw_output).get("repaired")) for v in mine)
        lines += ["", f"{model}: virgülden bölünen program {split[True]}/{len(mine)}, onarılan {repaired}.", ""]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="LLMath çözüm akışını bir soru setinde ölç")
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", default="qwen3-8b", choices=sorted(MODELS))
    parser.add_argument("--data", nargs="+", type=Path, default=[DATA_DIR / "main_v2.jsonl"])
    parser.add_argument("--lang", choices=["tr", "en"])
    parser.add_argument("--no-guard", action="store_true", help="sayı koruması kapalı")
    parser.add_argument("--no-deep", action="store_true", help="derin düşünme aşaması kapalı")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--report", action="store_true", help="yalnız raporu yazdır")
    args = parser.parse_args()
    init_db()
    with SessionLocal() as session:
        if args.report:
            run = session.scalars(select(Run).where(Run.name == args.name)).first()
            if run is None:
                sys.exit(f"çalıştırma bulunamadı: {args.name}")
            text = report(session, run)
            out = ROOT / "outputs" / f"{args.name}.md"
            out.write_text(text, encoding="utf-8")
            print(text)
            return 0
        spec = MODELS[args.model]
        ok, reason = model_status(spec)
        if not ok:
            sys.exit(f"model kullanılamıyor: {reason}")
        ids = []
        for path in args.data:
            import_questions(path)
            ids += [row["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
                    for row in [json.loads(line)] if not args.lang or row["lang"] == args.lang]
        run = get_or_create_run(session, args.name, {"pipeline": 1, "guard": not args.no_guard,
                                                     "deep": not args.no_deep, "sampling": sampling(spec)})
        session.commit()
        have = set(session.scalars(select(Response.question_id).where(
            Response.run_id == run.id, Response.model_key == spec.key, Response.strategy == SYSTEM)))
        todo = [i for i in dict.fromkeys(ids) if i not in have][: args.limit]
        print(f"{len(todo)} soru çözülecek ({len(have)} tanesi hazır)", flush=True)
        skipped = in_a_row = 0
        for n, qid in enumerate(todo, start=1):
            question = session.get(Question, qid)
            try:
                outcome = solve_question(question.text, spec, lang=question.lang, guard=not args.no_guard,
                                         deep=not args.no_deep)
            except LLMError as exc:
                print(f"! {qid}: {exc}", file=sys.stderr, flush=True)
                skipped, in_a_row = skipped + 1, in_a_row + 1
                if in_a_row == 3:     # not one odd question: the model is not answering at all
                    return 1
                continue
            in_a_row = 0
            status = store(session, run, question, spec.key, outcome)
            session.commit()
            print(f"[{n}/{len(todo)}] {qid} {outcome['label']} {status} {outcome['answer']} "
                  f"(anahtar {question.gold}) {outcome['seconds']} sn", flush=True)
        if skipped:
            print(f"{skipped} soru atlandı; aynı komut yalnız onları yeniden dener", flush=True)
    return int(skipped > 0)


if __name__ == "__main__":
    raise SystemExit(main())
