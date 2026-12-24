"""What the training changed: each small model before and after it, and the whole pipeline with the trained one.

Reads the runs egitim-1 (single answers) and sistem-<size>, sistem-sayi-<size> (the pipeline). The thinking stage
can be switched off afterwards from the stored answers, because it only runs after the two methods disagreed.

The rows "adlar onarılmış" run the stored programs again after guard.repair_names, for both models: the trained
ones name a variable elif after the person in the question, which is a Python keyword. This was found in the
results of the number set, so the unrepaired rows stay the main comparison.

Örnek: python scripts/compare_training.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from llmath.cascade import answers_agree, mcnemar_exact, wilson  # noqa: E402
from llmath.db import Question, Response, Run, SessionLocal  # noqa: E402
from llmath.guard import repair_names, split_numbers  # noqa: E402
from llmath.sandbox import run_code  # noqa: E402
from llmath.service import recheck  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.verify import verify  # noqa: E402

SIZES = {"0.6b": "0.6B", "1.7b": "1.7B", "4b": "4B", "8b": "8B"}
OLD_8B = {"main": "main-2", "number": ("numfmt-1", "numfmt-kumas-1")}     # the 8B model was measured before


def share(values: list[bool]) -> dict:
    low, high = wilson(sum(values), len(values))
    return {"k": sum(values), "n": len(values), "low": round(100 * low, 1), "high": round(100 * high, 1)}


def load(session, names, model: str) -> dict[tuple[str, str], tuple]:
    """(strategy, question) → (response, is it right, question) of one model's Turkish answers in some runs."""
    out = {}
    for name in names:
        run = session.scalars(select(Run).where(Run.name == name)).first()
        if run is None:
            continue
        rows = session.execute(select(Response, Question).join(Question, Question.id == Response.question_id).where(
            Response.run_id == run.id, Response.model_key == model, Response.error.is_(None), Question.lang == "tr"))
        for r, q in rows:
            out[(r.strategy, q.id)] = (r, recheck(r, q).status == "correct", q)
    return out


def is_number_item(q: Question) -> bool:
    return q.subset not in ("P1", "P2", "P3")


def named(rows: dict) -> dict:
    """Is each program right once keyword variables are renamed; only the programs this changes run again."""
    right = {key: ok for key, (_, ok, _) in rows.items() if key[0] == "pot"}
    changed = {key: code for key in right for code, names in [repair_names(rows[key][0].code or "")] if names}
    with ThreadPoolExecutor(4) as pool:
        for key, result in zip(changed, pool.map(run_code, changed.values())):
            response, _, q = rows[key]
            right[key] = verify(q.gold, program_answer(result)[0], q.answer_type, lang=q.lang, question=q.text,
                                solution=response.raw_output or "").status == "correct"
    return right


def before_after(session, size: str) -> dict:
    """Paired comparison on the questions that both the untrained and the trained model answered."""
    old_runs = ("egitim-1",) if size != "8b" else (OLD_8B["main"], *OLD_8B["number"])
    old, new = load(session, old_runs, f"qwen3-{size}"), load(session, ("egitim-1",), f"llmath-{size}")
    groups = defaultdict(lambda: ([], []))
    old_named, new_named = named(old), named(new)
    for key in sorted(old.keys() & new.keys()):
        strategy, q = key[0], old[key][2]
        name = "number" if is_number_item(q) else strategy
        for side, row in zip(groups[name], (old[key], new[key])):
            side.append(row[1])
        if strategy == "pot":
            for side, right in zip(groups[f"{name} named"], (old_named, new_named)):
                side.append(right[key])
        if name == "number":
            for side, row in zip(groups["split"], (old[key], new[key])):
                side.append(bool(split_numbers(q.text, row[0].code)))
        elif q.subset:
            for side, row in zip(groups[f"{strategy} {q.subset}"], (old[key], new[key])):
                side.append(row[1])
    out = {}
    for name, (a, b) in groups.items():
        lost, won, p = mcnemar_exact(a, b)
        out[name] = {"before": share(a), "after": share(b), "won": won, "lost": lost, "p": round(p, 4)}
    return out


def flow(session, run: str, model: str) -> dict | None:
    """The pipeline's run: its result as stored, and with the thinking stage switched off."""
    by_question = defaultdict(dict)
    for (strategy, qid), row in load(session, (run,), model).items():
        by_question[qid][strategy] = row
    items = [v for v in by_question.values() if "sistem" in v]
    if not items:
        return None
    result = {"cot": share([v["cot"][1] for v in items]), "pot": share([v["pot"][1] for v in items]),
              "deep_used": sum("deep" in v for v in items)}
    stored, plain = [], []
    for v in items:
        agreed = answers_agree(v["cot"][0].extracted_answer, v["pot"][0].extracted_answer)
        pick = v["cot"] if v["cot"][0].extracted_answer is not None else v["pot"]
        stored.append((v["sistem"][1], json.loads(v["sistem"][0].raw_output)["label"] == "guvenilir",
                       v["sistem"][0].latency_ms))
        plain.append((pick[1], agreed, v["cot"][0].latency_ms + v["pot"][0].latency_ms))
    for name, rows in (("with_deep", stored), ("without_deep", plain)):
        result[name] = {"all": share([ok for ok, _, _ in rows]), "trusted": share([ok for ok, t, _ in rows if t]),
                        "doubtful": share([ok for ok, t, _ in rows if not t]),
                        "seconds": round(sum(ms for *_, ms in rows) / len(rows) / 1000, 1)}
    return result


def show(s: dict) -> str:
    return f"{s['k']}/{s['n']} (%{100 * s['k'] / max(s['n'], 1):.1f})"


def tables(session) -> str:
    names = {"cot": "Adım adım", "pot": "Program", "number": "Sayı soruları, program", "split": "Virgülden bölünen program",
             "number named": "Sayı soruları, program (adlar onarılmış)", "pot named": "Program (adlar onarılmış)"}
    lines = ["# Eğitimden önce ve sonra", "", "| Model | Ölçüm | Önce | Sonra | Düzelen / bozulan | p |", "| --- |" + " --- |" * 5]
    flows = ["", "# Bütün akış", "", "| Model | Sorular | Adım adım | Program | Derin düşünme | LLMath | Güvenilir dediği | Şüpheli dediği | Ort. süre |",
             "| --- |" + " --- |" * 8]
    for size, label in SIZES.items():
        for name, g in sorted(before_after(session, size).items()):
            lines.append(f"| {label} | {names.get(name, name)} | {show(g['before'])} | {show(g['after'])} | {g['won']} / {g['lost']} | {g['p']} |")
        for run, title in ((f"sistem-{size}", "300 Türkçe soru"), (f"sistem-sayi-{size}", "85 sayı sorusu")):
            for model, version in ((f"qwen3-{size}", "eğitilmemiş"), (f"llmath-{size}", "eğitilmiş")):
                f = flow(session, run, model)
                if f is None:
                    continue
                for key, deep in (("with_deep", f"açık ({f['deep_used']} soruda)"), ("without_deep", "kapalı")):
                    x = f[key]
                    flows.append(f"| {label} {version} | {title} | {show(f['cot'])} | {show(f['pot'])} | {deep} | {show(x['all'])} | {show(x['trusted'])} | {show(x['doubtful'])} | {x['seconds']} sn |")
    return "\n".join(lines + flows) + "\n"


def main() -> None:
    with SessionLocal() as session:
        text = tables(session)
    (ROOT / "outputs" / "egitim-1.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
