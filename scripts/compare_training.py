"""What the training changed: each small model before and after it, and the whole pipeline with the trained one.

Reads the runs egitim-1 (single answers) and sistem-<size>, sistem-sayi-<size> (the pipeline), and the hard
questions kept out of the training (outputs/egitim/zor-olcum-<model>.jsonl). The 4B was trained a second time with
hard questions added; that row compares it with the first training. The thinking stage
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
from typing import NamedTuple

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

OLD_8B = ("main-2", "numfmt-1", "numfmt-kumas-1")     # the untrained 8B model was measured before, in these runs
HARD = ROOT / "outputs" / "egitim"


class Pair(NamedTuple):
    """Two models to compare on the same questions, and the pipeline runs that hold them."""
    label: str
    before: str
    after: str
    size: str
    versions: tuple[str, str] = ("eğitilmemiş", "eğitilmiş")

    @property
    def old_runs(self) -> tuple[str, ...]:
        return OLD_8B if self.before == "qwen3-8b" else ("egitim-1",)

    def flow_runs(self, model: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        if model == "qwen3-8b":
            return ("sistem-1",), ("sistem-sayi-1", "sistem-sayi-2")
        return (f"sistem-{self.size}",), (f"sistem-sayi-{self.size}",)


PAIRS = [Pair("1.7B", "qwen3-1.7b", "llmath-1.7b", "1.7b"), Pair("4B", "qwen3-4b", "llmath-4b", "4b"),
         Pair("4B, zor sorularla ikinci eğitim", "llmath-4b", "llmath-4b-zor", "4b", ("ilk eğitim", "ikinci eğitim")),
         Pair("8B", "qwen3-8b", "llmath-8b", "8b")]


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


def before_after(session, pair: Pair) -> dict:
    """Paired comparison on the questions that both models answered."""
    old, new = load(session, pair.old_runs, pair.before), load(session, ("egitim-1",), pair.after)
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


def hard(model: str) -> dict[str, dict]:
    """Right or wrong on the hard questions kept out of the training: question → {"cot": …, "pot": …}."""
    path = HARD / f"zor-olcum-{model}.jsonl"
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def hard_rows(pair: Pair) -> dict[str, dict]:
    old, new = hard(pair.before), hard(pair.after)
    ids, out = sorted(old.keys() & new.keys()), {}
    for strategy in ("cot", "pot") if ids else ():
        a, b = ([side[i][strategy] for i in ids] for side in (old, new))
        lost, won, p = mcnemar_exact(a, b)
        out[strategy] = {"before": share(a), "after": share(b), "won": won, "lost": lost, "p": round(p, 4)}
    return out


def flow(session, runs: tuple[str, ...], model: str) -> dict | None:
    """The pipeline's run: its result as stored, and with the thinking stage switched off."""
    by_question = defaultdict(dict)
    for (strategy, qid), row in load(session, runs, model).items():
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
    shown = set()
    for pair in PAIRS:
        rows = [(names.get(name, name), g) for name, g in sorted(before_after(session, pair).items())]
        rows += [(f"Ayrılan zor sorular, {names[name].lower()}", g) for name, g in hard_rows(pair).items()]
        for name, g in rows:
            lines.append(f"| {pair.label} | {name} | {show(g['before'])} | {show(g['after'])} | {g['won']} / {g['lost']} | {g['p']} |")
        for i, title in enumerate(("300 Türkçe soru", "85 sayı sorusu")):
            for model, version in zip((pair.before, pair.after), pair.versions):
                f = None if (model, title) in shown else flow(session, pair.flow_runs(model)[i], model)
                if f is None:
                    continue
                shown.add((model, title))
                for key, deep in (("with_deep", f"açık ({f['deep_used']} soruda)"), ("without_deep", "kapalı")):
                    x = f[key]
                    flows.append(f"| {pair.size.upper()} {version} | {title} | {show(f['cot'])} | {show(f['pot'])} | {deep} | {show(x['all'])} | {show(x['trusted'])} | {show(x['doubtful'])} | {x['seconds']} sn |")
    return "\n".join(lines + flows) + "\n"


def main() -> None:
    with SessionLocal() as session:
        text = tables(session)
    (ROOT / "outputs" / "egitim-1.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
