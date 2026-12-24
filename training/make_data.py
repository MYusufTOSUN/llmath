"""Build the training file: verified programs from templates, and the model's own verified solutions.

1. sablon   questions of templates_train.py with their programs; every program is run once here
2. gsm-pot  GSM8K-TR *training* questions; the base model writes the program for the question with guarded
            numbers, only answers that match the key are kept, and the pair is stored with the ORIGINAL
            Turkish text. The model so learns to read the comma itself.
3. gsm-cot  the same source, step by step, so that the training does not cost the first method

Evaluation questions never enter: a question that shares its text or its set of numbers and answer with an
item of main_v1, main_v2, the number sets or the pilot is dropped.

Örnek: python training/make_data.py templates && python training/make_data.py own --pot 1200 --cot 500
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llmath.config import DATA_DIR, MODELS  # noqa: E402
from llmath.extract import extract_answer, extract_code  # noqa: E402
from llmath.guard import protect_numbers  # noqa: E402
from llmath.llm import chat  # noqa: E402
from llmath.prompts import build_messages  # noqa: E402
from llmath.sandbox import check_code, run_code  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.verify import verify  # noqa: E402
from scripts.build_main_set import turkish_number_fixes  # noqa: E402
from training.templates_train import T, make  # noqa: E402

OUT = ROOT / "outputs" / "egitim"
EVALUATION = ["main_v1.jsonl", "main_v2.jsonl", "number_format_v1.jsonl", "number_format_kumas_v1.jsonl", "pilot.jsonl"]


def signature(text: str, gold: str) -> tuple:
    return tuple(sorted(re.findall(r"\d+", text))), re.sub(r"\s", "", str(gold))


def plain(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def evaluation_items() -> tuple[set, set]:
    rows = [json.loads(line) for name in EVALUATION for line in (DATA_DIR / name).read_text(encoding="utf-8").splitlines()]
    return {plain(r["text"]) for r in rows}, {signature(r["text"], r["gold"]) for r in rows}


def write(path: Path, rows: list[dict], mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def example(source: str, question: str, strategy: str, reply: str, key: str) -> dict:
    return {"source": source, "key": key,
            "messages": build_messages(question, strategy, "tr") + [{"role": "assistant", "content": reply}]}


def templates(per_template: int, seed: int) -> None:
    texts, _ = evaluation_items()
    rng, items = random.Random(seed), {}
    for name in T:
        seen = 0
        for _ in range(per_template * 20):              # some templates have few distinct questions
            if seen == per_template:
                break
            item = make(name, rng)
            if item.text in items or plain(item.text) in texts:
                continue
            items[item.text] = item
            seen += 1
    answers = {}
    for item in items.values():                          # our own programs, so they run in this process
        problems = check_code(item.program)
        if problems:
            sys.exit(f"{item.template}: sandbox reddeder: {problems}")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            exec(compile(item.program, item.template, "exec"), {})
        answers[item.text] = printed.getvalue().strip()
        if not answers[item.text]:
            sys.exit(f"{item.template}: program bir şey yazdırmadı")
    for text, answer in random.Random(seed).sample(sorted(answers.items()), 8):
        print("  ", answer, "|", text)
    rows = [example("sablon", i.text, "pot", f"```python\n{i.program}\n```", i.template) for i in items.values()]
    write(OUT / "sablon.jsonl", rows)
    print(f"{len(rows)} şablon örneği, hepsinin programı çalıştı")


def gsm_train() -> list[dict]:
    """GSM8K-TR training rows with the English answer key."""
    import httpx
    import pandas as pd

    def parquet(dataset: str, config: str, split: str) -> pd.DataFrame:
        cache = OUT / f"{dataset.replace('/', '_')}-{split}.parquet"
        if not cache.exists():
            files = httpx.get("https://datasets-server.huggingface.co/parquet", params={"dataset": dataset},
                              timeout=60).json()["parquet_files"]
            url = next(f["url"] for f in files if f["config"] == config and f["split"] == split)
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(httpx.get(url, follow_redirects=True, timeout=300).content)
        return pd.read_parquet(io.BytesIO(cache.read_bytes()))

    english, turkish = parquet("openai/gsm8k", "main", "train"), parquet("bezir/gsm8k-tr", "default", "test")
    texts, signatures = evaluation_items()
    gold = [a.split("####")[-1].strip().replace(",", "") for a in english["answer"]]
    rows, offset = [], 0
    # The file holds the training translations first, in order but with a few rows missing; a row is used
    # only when its numbers and answer equal those of a nearby English row.
    index: dict[tuple, list[int]] = {}
    for i, (q, g) in enumerate(zip(english["question"], gold)):
        index.setdefault(signature(q, g), []).append(i)
    for t, row in enumerate(turkish.itertuples()):
        if t >= 7400:                                   # the translations of the test questions follow
            break
        answer = str(row.answer).split("####")[-1].strip().replace(",", "").replace(".", "")
        key = signature(row.question, answer)
        near = [i for i in index.get(key, []) if abs(i - t - offset) <= 40]
        if not near or plain(row.question) in texts or key in signatures:
            continue
        offset = near[0] - t
        text, _ = turkish_number_fixes(row.question)       # this source writes 1.5 where Turkish has 1,5
        rows.append({"id": f"gsm-train-{near[0]}", "text": text, "gold": gold[near[0]]})
    return rows


def own(pot: int, cot: int, seed: int) -> None:
    rows, spec = gsm_train(), MODELS["qwen3-8b"]
    random.Random(seed).shuffle(rows)
    # questions with a decimal or a thousands separator teach the most, so they come first
    rows.sort(key=lambda r: not re.search(r"\d[.,]\d", r["text"]))
    print(f"{len(rows)} uygun eğitim sorusu, {sum(bool(re.search(r'[0-9][.,][0-9]', r['text'])) for r in rows)} tanesi ayırıcılı", flush=True)
    for strategy, count, name in (("pot", pot, "gsm-pot"), ("cot", cot, "gsm-cot")):
        path = OUT / f"{name}.jsonl"
        done = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        tried_path = OUT / f"{name}.denendi"
        tried = set(tried_path.read_text().split()) if tried_path.exists() else set()
        kept = len(done)
        for row in rows:
            if kept >= count:
                break
            if row["id"] in tried:
                continue
            question = protect_numbers(row["text"])[0] if strategy == "pot" else row["text"]
            reply = chat(spec, build_messages(question, strategy, "tr"))
            if strategy == "pot":
                code = extract_code(reply.text)
                answer = program_answer(run_code(code))[0] if code else None
                text = f"```python\n{code}\n```"
            else:
                answer, text = extract_answer(reply.text).answer, reply.text
            tried.add(row["id"])
            with tried_path.open("a") as handle:
                handle.write(row["id"] + "\n")
            if reply.finish_reason != "length" and verify(row["gold"], answer, lang="tr", question=row["text"],
                                                          solution=reply.text).status == "correct":
                write(path, [example(name, row["text"], strategy, text, row["id"])], "a")
                kept += 1
                if kept % 50 == 0:
                    print(f"{name}: {kept}/{count}, denenen {len(tried)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Eğitim verisini hazırla")
    parser.add_argument("part", choices=["templates", "own"])
    parser.add_argument("--per-template", type=int, default=28)
    parser.add_argument("--pot", type=int, default=1200)
    parser.add_argument("--cot", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    if args.part == "templates":
        templates(args.per_template, args.seed)
    else:
        own(args.pot, args.cot, args.seed)


if __name__ == "__main__":
    main()
