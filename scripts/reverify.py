"""Re-verify every answer of a run with the current sandbox and verifier.

Use it after a change to the sandbox or the verifier, so that all answers of a run are judged by
the same rules. Models are not called again: stored outputs and programs are reused. Programs that
the sandbox blocked or that timed out are executed again (a timeout depends on how busy the
machine was), and so are programs whose stored output has U+FFFD characters (before 2026-10-22 the
sandbox read Turkish output in the wrong encoding). Changed verdicts are written to
outputs/reverify-<run>-<time>.csv for the record.

--report only compares: it re-verifies the stored answers with the current verifier, runs no program,
writes nothing to the database, and writes a Markdown report of the verdicts that would change to
outputs/yeniden-dogrulama-<run>-<time>.md. It also separates the effect of the ambiguous-number rule from
any other difference: the same answers are verified once more the old way (both readings of an
ambiguous number tried, as before 2026-11-07).

Çalıştırma: python scripts/reverify.py --name main-1 [--dry-run | --report]
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from llmath.db import Question, Response, Run, SessionLocal, Verification, init_db  # noqa: E402
from llmath.sandbox import TIMEOUT_MESSAGE as TIMEOUT  # noqa: E402
from llmath.sandbox import run_code  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.verify import Verdict, solution_text, verify  # noqa: E402


def rerun(response: Response) -> None:
    result = run_code(response.code)
    response.extracted_answer, response.extraction_method = program_answer(result)
    response.exec_stdout, response.exec_error = result.stdout, result.stderr or None


def current_verdict(gold: str, answer: str | None, answer_type: str | None, raw_output: str | None,
                    exec_stdout: str | None, lang: str | None, question: str | None) -> Verdict:
    return verify(gold, answer, answer_type, solution=solution_text(raw_output, exec_stdout), lang=lang,
                  question=question)


def pct(correct: int, n: int) -> str:
    return f"%{100 * correct / n:.1f}".replace(".", ",") if n else "—"


def report(session, run: Run, out: Path) -> dict:
    """Compare stored verdicts with the current verifier without touching the database."""
    rows = session.execute(
        select(Response.id, Response.model_key, Response.strategy, Response.extracted_answer, Response.raw_output,
               Response.exec_stdout, Verification.status, Question.id, Question.lang, Question.gold,
               Question.answer_type, Question.text)
        .join(Verification, Verification.response_id == Response.id)
        .join(Question, Question.id == Response.question_id)
        .where(Response.run_id == run.id, Response.error.is_(None))
        .order_by(Response.id)).all()
    cells: dict[tuple, Counter] = defaultdict(Counter)
    changed, rules, drift = [], Counter(), 0
    for (rid, model, strategy, answer, raw, stdout, stored, qid, lang, gold, answer_type, text) in rows:
        new = current_verdict(gold, answer, answer_type, raw, stdout, lang, text)
        old_way = verify(gold, answer, answer_type)   # both readings tried, as before the rule
        drift += old_way.status != stored
        if new.number_rule:
            rules[(new.number_rule, new.reading_sensitive)] += 1
        cell = cells[(model, strategy, lang)]
        cell["n"] += 1
        cell["old"] += stored == "correct"
        cell["new"] += new.status == "correct"
        if new.status != stored:
            cell["changed"] += 1
            changed.append({"question": qid, "model": model, "strategy": strategy, "lang": lang, "old": stored,
                            "new": new.status, "answer": answer, "gold": gold, "rule": new.number_rule or "—",
                            "sensitive": new.reading_sensitive})
    total = Counter()
    for cell in cells.values():
        total.update(cell)
    lines = [f"# Yeniden doğrulama farkı: {run.name}", "",
             f"{len(rows)} cevap, model çağrılmadan ve program çalıştırılmadan güncel doğrulayıcıyla yeniden "
             "değerlendirildi. Veritabanına bir şey yazılmadı.", "",
             f"- Değişen karar: **{len(changed)}**",
             f"- Doğru: {total['old']} → {total['new']} ({pct(total['old'], total['n'])} → {pct(total['new'], total['n'])})",
             f"- Doğru olmayan: {total['n'] - total['old']} → {total['n'] - total['new']}",
             f"- Kayıtlı karar ile eski yolla (iki okuma da denenerek) bugün verilen karar arasındaki fark: {drift} "
             "(0 ise bütün değişiklik belirsiz sayı kuralından gelir)", "",
             "## Belirsiz yazımların okunması", "", "| Kural | Öteki okuma kararı değiştirirdi | Cevap |",
             "| --- | --- | ---: |"]
    lines += [f"| {rule} | {'evet' if sensitive else 'hayır'} | {n} |" for (rule, sensitive), n in sorted(rules.items())]
    lines += ["", "## Model × strateji × dil", "",
              "| Model | Strateji | Dil | Cevap | Değişen | Doğru (kayıtlı → yeni) | Doğruluk (kayıtlı → yeni) |",
              "| --- | --- | --- | ---: | ---: | --- | --- |"]
    for (model, strategy, lang), c in sorted(cells.items()):
        lines.append(f"| {model} | {strategy} | {lang} | {c['n']} | {c['changed']} | {c['old']} → {c['new']} "
                     f"| {pct(c['old'], c['n'])} → {pct(c['new'], c['n'])} |")
    lines += ["", "## Değişen kararlar", "",
              "| Soru | Model | Strateji | Dil | Kayıtlı | Yeni | Çıkarılan cevap | Anahtar | Kural | Okumaya duyarlı |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    lines += [f"| {c['question']} | {c['model']} | {c['strategy']} | {c['lang']} | {c['old']} | {c['new']} "
              f"| `{c['answer']}` | `{c['gold']}` | {c['rule']} | {'evet' if c['sensitive'] else 'hayır'} |"
              for c in changed]
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"n": len(rows), "changed": len(changed), "old": total["old"], "new": total["new"], "drift": drift,
            "rules": rules, "by_model": Counter((c["model"], c["old"], c["new"]) for c in changed)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bir çalıştırmanın cevaplarını güncel kodla yeniden doğrula")
    parser.add_argument("--name", required=True, help="çalıştırma adı")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="değişiklikleri göster ama kaydetme")
    mode.add_argument("--report", action="store_true",
                      help="yalnız fark raporu: program çalıştırmaz, veritabanına yazmaz")
    args = parser.parse_args()
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")   # every pass keeps its own record

    if args.report:
        with SessionLocal() as session:
            run = session.scalars(select(Run).where(Run.name == args.name)).first()
            if run is None:
                sys.exit(f"çalıştırma bulunamadı: {args.name}")
            out = ROOT / "outputs" / f"yeniden-dogrulama-{args.name}-{stamp}.md"
            summary = report(session, run, out)
        print(f"{summary['n']} cevap karşılaştırıldı, {summary['changed']} karar değişirdi "
              f"(doğru {summary['old']} → {summary['new']}); kayıtlı ile eski yol arasındaki fark {summary['drift']}.")
        for (model, old, new), count in sorted(summary["by_model"].items()):
            print(f"  {model:18} {old} → {new}: {count}")
        print(f"ayrıntı: {out}")
        return

    init_db()   # the verdict columns of the current schema
    with SessionLocal() as session, session.no_autoflush:
        run = session.scalars(select(Run).where(Run.name == args.name)).first()
        if run is None:
            sys.exit(f"çalıştırma bulunamadı: {args.name}")
        rows = session.execute(
            select(Response, Verification, Question)
            .join(Verification, Verification.response_id == Response.id)
            .join(Question, Question.id == Response.question_id)
            .where(Response.run_id == run.id, Response.error.is_(None))   # API failures have no answer
            .order_by(Response.id)).all()

        changes, reruns = [], 0
        for response, verification, question in rows:
            before = (verification.status, verification.layer, response.extracted_answer)
            garbled = "�" in (response.exec_stdout or "")   # Turkish output read in the wrong encoding
            if response.code and (response.extraction_method == "blocked" or response.exec_error == TIMEOUT or garbled):
                rerun(response)
                reruns += 1
            verdict = current_verdict(question.gold, response.extracted_answer, question.answer_type,
                                      response.raw_output, response.exec_stdout, question.lang, question.text)
            if (verdict.status, response.extracted_answer) != (before[0], before[2]):
                changes.append({"response_id": response.id, "question_id": question.id,
                                "model": response.model_key, "strategy": response.strategy,
                                "old_status": before[0], "new_status": verdict.status,
                                "old_layer": before[1], "new_layer": verdict.layer,
                                "old_answer": before[2], "new_answer": response.extracted_answer})
            verification.status, verification.layer, verification.detail = verdict.status, verdict.layer, verdict.detail
            verification.ambiguous_format, verification.normalized = verdict.ambiguous_format, verdict.normalized
            verification.number_rule, verification.reading_sensitive = verdict.number_rule, verdict.reading_sensitive

        if args.dry_run:
            session.rollback()
        else:
            session.commit()

    out = ROOT / "outputs" / f"reverify-{args.name}-{stamp}{'-onizleme' if args.dry_run else ''}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(changes[0]) if changes else ["response_id"])
        writer.writeheader()
        writer.writerows(changes)
    print(f"{len(rows)} cevap yeniden doğrulandı, {reruns} program yeniden çalıştırıldı, "
          f"{len(changes)} karar ya da cevap değişti ({'kaydedilmedi' if args.dry_run else 'kaydedildi'}).")
    for (model, old, new), count in sorted(Counter((c["model"], c["old_status"], c["new_status"])
                                                   for c in changes).items()):
        print(f"  {model:18} {old} → {new}: {count}")
    print(f"ayrıntı: {out}")


if __name__ == "__main__":
    main()
