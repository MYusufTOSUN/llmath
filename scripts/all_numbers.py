"""Every measured number of the project in one place, for the report and the slides.

outputs/sayilar/SAYILAR.md    all tables: accuracy, languages, methods, error types, number tests, system, training
outputs/sayilar/cevaplar.csv  one row per stored answer, for any comparison that is not in the tables
outputs/sayilar/notlar.md     measurements that are not in the database, written by hand; added to the end

All verdicts are those of the current verifier. Running it again after a new measurement refreshes everything.

Örnek: python scripts/all_numbers.py [--copy başka_dosya.md --head başlık.md]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import select  # noqa: E402

from llmath.cascade import Attempt, mcnemar_exact, simulate, to_markdown, wilson  # noqa: E402
from llmath.cascade import report as cascade_report  # noqa: E402
from llmath.db import Annotation, Question, Run, SessionLocal  # noqa: E402
from llmath.guard import repair_split, split_numbers  # noqa: E402
from llmath.judge import agreement, agreement_text  # noqa: E402
from llmath.refine import summary, summary_text  # noqa: E402
from llmath.sandbox import run_code  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.taxonomy import ERROR_TYPES, UNDETERMINED, read_label, run_status  # noqa: E402
from llmath.verify import verify  # noqa: E402
from scripts import report as run_report  # noqa: E402
from scripts.compare_training import tables as training_tables  # noqa: E402
from scripts.evaluate_pipeline import report as system_report  # noqa: E402
from scripts.export_web_data import JUDGES, rows_of  # noqa: E402

OUT = ROOT / "outputs" / "sayilar"
STATUS = {"tamamlandi": "Tamamlandı", "token_siniri": "Token sınırında kesildi", "zaman_asimi": "Program zaman aşımı"}


def pct(k: int, n: int) -> str:
    return f"%{100 * k / n:.1f} ({k}/{n})" if n else "—"


def interval(values: list[bool]) -> str:
    low, high = wilson(sum(values), len(values))
    return f"%{100 * low:.1f}–{100 * high:.1f}"


run_report.pct, run_report.interval = pct, interval      # one decimal, so that no rounding has to be guessed later


def table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |",
            *("| " + " | ".join(str(c) for c in row) + " |" for row in rows)]


def average(values: list) -> str:
    values = [v for v in values if v is not None]
    return f"{sum(values) / len(values):.1f}" if values else "—"


def data_section(session) -> list[str]:
    lines = ["## Veri setleri", ""]
    rows = []
    for path in sorted((ROOT / "data").glob("*.jsonl")):
        items = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        count = Counter(f"{i.get('subset', '—')}-{i.get('lang', '—')}" for i in items)
        rows.append([path.name, len(items), ", ".join(f"{k}: {v}" for k, v in sorted(count.items()))])
    for path in sorted((ROOT / "outputs" / "egitim").glob("*.jsonl")):
        rows.append([f"eğitim: {path.name}", sum(1 for _ in path.open(encoding="utf-8")), "eğitim verisi"])
    return lines + table(["Dosya", "Öğe", "Dağılım"], rows)


def overview(runs: dict) -> list[str]:
    rows = []
    for name, answers in runs.items():
        groups = defaultdict(list)
        for r, v, q in answers:
            groups[(r.model_key, r.strategy, q.lang)].append((r, v.status == "correct"))
        for (model, strategy, lang), items in sorted(groups.items()):
            ok = [c for _, c in items]
            rows.append([name, model, strategy, lang, pct(sum(ok), len(ok)), interval(ok),
                         average([r.latency_ms / 1000 if r.latency_ms else None for r, _ in items]),
                         average([r.input_tokens for r, _ in items]), average([r.output_tokens for r, _ in items]),
                         sum(r.finish_reason == "length" for r, _ in items)])
    return ["## Bütün çalıştırmalar", ""] + table(["Çalıştırma", "Model", "Yöntem", "Dil", "Doğru", "%95 GA", "Ort. süre (sn)",
                                                    "Ort. girdi token", "Ort. çıktı token", "Kesilen"], rows)


def cascades(name: str, answers) -> list[str]:
    attempts = {(r.model_key, r.strategy, r.question_id): Attempt(r.extracted_answer, v.status == "correct", r.cost_usd or 0.0,
                                                                  (r.latency_ms or 0) / 1000) for r, v, _ in answers}
    questions, models, lines = {q.id: q for *_, q in answers}, {r.model_key for r, *_ in answers}, []
    for cheap in ("qwen3-8b", "llama3.1-8b", "qwen3-8b-think"):
        if {cheap, "gemini-flash-lite"} <= models:
            decisions, missing = simulate(attempts, questions, cheap, "gemini-flash-lite")
            if decisions:
                result = cascade_report(attempts, decisions, cheap, "gemini-flash-lite")
                lines += ["", f"#### {name}", "", to_markdown({**result, "missing": missing}).replace("## ", "", 1), "",
                          "Tam sayılar: " + ", ".join(f"{r['yöntem']} {pct(r['doğru'], r['n'])}" for r in result["rows"])]
    return lines


def translations(old, new) -> list[str]:
    def outcomes(answers) -> dict:
        return {(r.model_key, r.strategy, q.subset, q.pair_id): v.status == "correct" for r, v, q in answers
                if q.lang == "tr" and q.subset in ("P1", "P2")}
    a, b, rows = outcomes(old), outcomes(new), []
    for key in sorted({k[:3] for k in a} & {k[:3] for k in b}):
        ids = [k for k in b if k[:3] == key and k in a]
        x, y = [a[k] for k in ids], [b[k] for k in ids]
        lost, won, p = mcnemar_exact(x, y)
        rows.append([*key, pct(sum(x), len(x)), pct(sum(y), len(y)), lost, won, f"{p:.4f}"])
    return ["## Eski makine çevirisi (main-1) ve yeni çeviri (main-2)", ""] + table(
        ["Model", "Yöntem", "Alt küme", "Eski", "Yeni", "Yalnız eskide doğru", "Yalnız yenide doğru", "p"], rows)


def numbers(runs: dict) -> list[str]:
    """Accuracy and split decimals of the number tests, and what the repair changes on the stored programs."""
    rows, repair = [], []
    for name, answers in runs.items():
        special, groups = name.startswith(("numfmt", "sistem", "egitim")), defaultdict(list)
        for r, v, q in answers:
            if r.strategy == "pot" and q.lang == "tr" and (special or name == "main-2"):
                groups[r.model_key].append((r, v.status == "correct", q))
        for model, items in sorted(groups.items()):
            split = [(bool(split_numbers(q.text, r.code)), ok) for r, ok, q in items]
            rows.append([name, model, pct(sum(ok for _, ok in split), len(split)), pct(sum(s for s, _ in split), len(split)),
                         sum(s and not ok for s, ok in split)])
            count = Counter(n=len(items), once=sum(ok for _, ok, _ in items))
            for r, ok, q in items:
                fixed = ok
                code, found = repair_split(q.text, r.code) if r.code else (None, [])
                if found:
                    answer, _ = program_answer(run_code(code))
                    fixed = verify(q.gold, answer, q.answer_type, lang="tr", question=q.text).status == "correct"
                    count.update(onarilan=1, duzelen=fixed and not ok, bozulan=ok and not fixed)
                count["sonra"] += fixed
            repair.append([name, model, count["n"], count["once"], count["sonra"], count["onarilan"], count["duzelen"], count["bozulan"]])
    return (["## Sayı yazımı: Türkçe programlar", ""]
            + table(["Çalıştırma", "Model", "Doğru", "Virgülden bölünen program", "Bölünen ve yanlış"], rows)
            + ["", "### Kesin onarım, kayıtlı programlarda", ""]
            + table(["Çalıştırma", "Model", "Program", "Onarımdan önce doğru", "Sonra doğru", "Onarılan", "Düzelen", "Bozulan"], repair))


def labels_of(session, ids: set[int]) -> dict[int, Annotation]:
    best = {}
    for a in session.scalars(select(Annotation).where(Annotation.annotator.in_(JUDGES))):
        rank = JUDGES.index(a.annotator)
        if a.response_id in ids and rank < best.get(a.response_id, (99, None))[0]:
            best[a.response_id] = (rank, a)
    return {k: a for k, (_, a) in best.items()}


def error_code(r, label: Annotation | None) -> str:
    if label:
        return read_label(label.error_type, label.newman_stage, label.error_subtype, label.local_notation).error_type
    return "etiketsiz" if r.raw_output or r.code else UNDETERMINED


def errors(session, answers) -> list[str]:
    """Wrong answers of main-2 by error type, stage and run status, split by model, method and language."""
    wrong = [(r, q) for r, v, q in answers if v.status != "correct"]
    labels = labels_of(session, {r.id for r, _ in wrong})
    names = {**{c: f"{c} {t.name}" for c, t in ERROR_TYPES.items()}, UNDETERMINED: "Belirlenemedi", "etiketsiz": "Henüz etiketlenmedi"}
    lines = ["## Hata türleri (main-2)", "", f"Yanlış cevap: {len(wrong)}, hakem etiketi olan: {len(labels)}. "
             f"Etiketleyenler: {dict(Counter(a.annotator for a in labels.values()))}"]
    codes = {r.id: error_code(r, labels.get(r.id)) for r, _ in wrong}
    stages = {i: read_label(a.error_type, a.newman_stage, a.error_subtype, a.local_notation).stage or "—" for i, a in labels.items()}
    for title, value in (("Model ve yöntem", lambda r, q: f"{r.model_key} {r.strategy}"), ("Model ve dil", lambda r, q: f"{r.model_key} {q.lang}"),
                         ("Alt küme ve dil", lambda r, q: f"{q.subset} {q.lang}")):
        cells = defaultdict(Counter)
        for r, q in wrong:
            cells[value(r, q)][codes[r.id]] += 1
        columns = sorted(cells)
        lines += ["", f"### {title}", ""] + table(["Tür", *columns, "Toplam"], [
            [names.get(c, c), *(cells[k][c] for k in columns), sum(cells[k][c] for k in columns)]
            for c in names if any(cells[k][c] for k in columns)] + [["Toplam yanlış", *(sum(cells[k].values()) for k in columns), len(wrong)]])
    models = sorted({r.model_key for r, _ in wrong})
    by_stage, by_status = defaultdict(Counter), defaultdict(Counter)
    for r, _ in wrong:
        by_status[run_status(r.finish_reason, r.exec_error)][r.model_key] += 1
        if r.id in stages:
            by_stage[stages[r.id]][r.model_key] += 1
    for title, cells in (("Newman aşaması (etiketlenenler)", by_stage), ("Çalıştırma durumu (bütün yanlışlar)", by_status)):
        lines += ["", f"### {title}", ""] + table(["", *models], [[STATUS.get(k, k), *(cells[k][m] for m in models)] for k in sorted(cells)])
    return lines


def judges(session) -> list[str]:
    lines = ["## Etiketleyenler arası uyum", ""]
    for name in ("main-1", "main-2"):
        run = session.scalars(select(Run).where(Run.name == name)).first()
        who = sorted(session.scalars(select(Annotation.annotator).distinct()))
        for i, first in enumerate(who):
            for second in who[i + 1:]:
                result = agreement(session, run.id, first, second)
                if result["n"]:
                    lines.append(f"- {name}: {agreement_text(result)}")
    return lines


def write_csv(session, runs: dict) -> int:
    labels, count = labels_of(session, {r.id for rows in runs.values() for r, *_ in rows}), 0
    with (OUT / "cevaplar.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["calistirma", "soru", "cift", "alt_kume", "dil", "duzey", "model", "yontem", "anahtar", "cevap", "dogru", "karar",
                      "katman", "hata_turu", "asama", "durum", "sure_ms", "girdi_token", "cikti_token", "maliyet_usd"])
        for name, rows in runs.items():
            for r, v, q in rows:
                a = labels.get(r.id)
                out.writerow([name, q.id, q.pair_id, q.subset, q.lang, q.difficulty, r.model_key, r.strategy, q.gold, r.extracted_answer,
                              int(v.status == "correct"), v.status, v.layer, error_code(r, a) if a else "", a.newman_stage if a else "",
                              run_status(r.finish_reason, r.exec_error), r.latency_ms, r.input_tokens, r.output_tokens, r.cost_usd])
                count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Projenin bütün sayısal sonuçları tek dosyada")
    parser.add_argument("--copy", type=Path, help="aynı metnin yazılacağı ikinci dosya")
    parser.add_argument("--head", type=Path, help="ikinci dosyanın başına eklenecek metin")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as session:
        names = [n for n in session.scalars(select(Run.name).order_by(Run.id)) if n not in ("smoke", "etkileşimli")]
        runs = {n: rows for n in names if (rows := rows_of(session, n))}
        parts = [["# LLMath: bütün sayısal sonuçlar", "", f"Son güncelleme: {datetime.now():%Y-%m-%d %H:%M}. Kararlar güncel doğrulayıcınındır. "
                  "cot = adım adım, pot = program, deep = derin düşünme, sistem = LLMath'in son cevabı. "
                  "P1 = GSM8K, P2 = MATH, P3 = kendi Türkçe şablonlarımız. GA = Wilson %95 güven aralığı, p = McNemar kesin testi."],
                 data_section(session), overview(runs)]
        for name in ("pilot-1", "main-1", "main-2"):
            parts.append([f"## Ayrıntı: {name}"])
            for section in (run_report.accuracy_table, run_report.language_table, run_report.strategy_table, run_report.level_table,
                            run_report.verifier_table):
                if lines := section(runs[name]):
                    parts.append([lines[0].replace("## ", "### ", 1), *lines[1:]])
        parts.append(["## Kademeli çözüm (güçlü model: Gemini Flash-Lite)", *cascades("main-1", runs["main-1"]), *cascades("main-2", runs["main-2"])])
        ids = {n: session.scalar(select(Run.id).where(Run.name == n)) for n in ("main-1", "main-1-refine")}
        parts.append(["## Geri bildirimle düzeltme (main-1; koşu sırasında kaydedilen kararlarla)", "", "```", *(
            summary_text(summary(session, ids["main-1-refine"], ids["main-1"], m)) for m in ("qwen3-8b", "gemini-flash-lite")), "```"])
        parts += [translations(runs["main-1"], runs["main-2"]), numbers(runs), errors(session, runs["main-2"]), judges(session)]
        parts.append(["## LLMath'in kendi akışı"])
        for name in runs:
            if name.startswith("sistem"):
                parts.append([system_report(session, session.scalars(select(Run).where(Run.name == name)).one()).strip().replace("# ", "### ", 1)])
        parts.append([training_tables(session).strip().replace("# ", "## ")])
        count = write_csv(session, runs)
    notes = OUT / "notlar.md"
    if notes.exists():
        parts.append([notes.read_text(encoding="utf-8").strip()])
    text = "\n\n".join("\n".join(p) for p in parts) + "\n"
    (OUT / "SAYILAR.md").write_text(text, encoding="utf-8")
    if args.copy:
        args.copy.write_text((args.head.read_text(encoding="utf-8") if args.head else "") + text, encoding="utf-8")
    print(f"SAYILAR.md {len(text) / 1000:.0f} KB, cevaplar.csv {count} satır")


if __name__ == "__main__":
    main()
