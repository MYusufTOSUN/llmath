"""Hard training examples: MATH *training* questions, translated by a local model and solved by the local Qwen3 8B.

1. translate  Gemma 4 (Apache 2.0, local) puts the English question into Turkish; the translation is kept only
              when every formula and every number of the original is still there. In a trial Qwen3 8B itself kept
              the formulas but changed meanings ("obtuse" became "dar açılı"), so it only solves.
2. solve      Qwen3 8B solves the Turkish text step by step and with a program, a wrong answer is tried
              again with sampling; only solutions whose answer matches the key of MATH are kept

No cloud model takes part. Questions of our evaluation sets are dropped as in make_data.py, and so are
questions with a figure. Every tried question is written down at once, so a stopped step goes on.

Örnek: python training/make_hard.py translate --count 1500 && python training/make_hard.py solve
       python training/make_hard.py build
"""

from __future__ import annotations

import argparse
import json
import random
import re
import socket
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

from llmath.engine import prompt_text, server_path  # noqa: E402
from llmath.extract import extract_answer, extract_code, last_boxed  # noqa: E402
from llmath.guard import protect_numbers, repair_names  # noqa: E402
from llmath.prompts import build_messages  # noqa: E402
from llmath.sandbox import run_code  # noqa: E402
from llmath.solver import program_answer  # noqa: E402
from llmath.verify import verify  # noqa: E402
from training.make_data import OUT, evaluation_items, example, plain, signature, write  # noqa: E402

LEVELS = {5: 0.35, 4: 0.30, 3: 0.25, 2: 0.10}      # the share of each difficulty
FIGURE = re.compile(r"\[asy\]|\bfigure|\bdiagram|\bshown\b|\bpictured?\b|\bgraph (?:below|above)|\bbelow is\b"
                    r"|\b(?:nickel|dime|quarter|penny|pennies)s?\b|\bletters? (?:in|of) (?:the )?word|\balphabet", re.I)   # and what does not survive translation
MATH = re.compile(r"\$\$.*?\$\$|\\\[.*?\\\]|\\\(.*?\\\)|\\begin\{(\w+\*?)\}.*?\\end\{\1\}|(?<!\\)\$(?:\\.|[^$\\])*\$", re.S)
OTHER_SCRIPT = re.compile(r"[\u0400-\u04ff\u0600-\u06ff\u3000-\u9fff\uac00-\ud7af]")
TRANSLATE = (
    "Aşağıdaki İngilizce matematik sorusunu Türkçeye çevir. Türkiye'deki ders kitaplarının dilini kullan, "
    "cümleler doğal ve açık olsun.\n"
    "- Soruyu çözme, açıklama ekleme; yalnızca çeviriyi yaz.\n"
    "- $...$, $$...$$ ve \\[...\\] içindeki her şeyi harfi harfine aynı bırak.\n"
    "- Formül dışındaki sayıları da koru: rakamla yazılanı rakamla, yazıyla yazılanı yazıyla ver.\n"
    "- Hiçbir koşulu atlama (pozitif, tam sayı, birbirinden farklı, en az, en çok, sadeleşmiş gibi).\n"
    "- 'Eğer ... ise' ve 'öyle ki' kalıplarını kullanma; '... ise ... kaçtır?' ya da '... bulunuz.' de.\n"
    "- Formül dışındaki ondalık sayıyı virgülle (3.5 yerine 3,5), yüzdeyi işareti başta (%20) yaz.\n"
    "- Terimler: supplementary angles = bütünler açılar, complementary angles = tümler açılar, positive integer = pozitif tam sayı, real number = gerçel sayı, remainder = kalan, "
    "greatest common divisor = en büyük ortak bölen, least common multiple = en küçük ortak kat, "
    "relatively prime = aralarında asal, common fraction = sadeleştirilmiş kesir, at random = rastgele, "
    "probability = olasılık, slope = eğim, vertex = köşe (parabolde tepe noktası), circle = çember, "
    "right triangle = dik üçgen, hypotenuse = hipotenüs, perimeter = çevre, area = alan, "
    "units digit = birler basamağı, proper divisor = kendisi dışındaki bölen, domain = tanım kümesi, "
    "range = görüntü kümesi, arithmetic sequence = aritmetik dizi, root = kök, base = taban, "
    "coordinate plane = koordinat düzlemi, midpoint = orta nokta, degree = derece, consecutive = ardışık, "
    "multiple = kat, divisor = bölen, digit = rakam (basamaktaki), two-digit number = iki basamaklı sayı, "
    "integer = tam sayı, inverse = ters, fair coin = hilesiz para, die = zar, with replacement = geri koyarak.\n\n"
    "Soru:\n{question}")


class Server:
    """llama.cpp with a few answers written side by side, which is faster than one after another."""

    def __init__(self, model: str, slots: int, context: int) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        log = (OUT / "zor-motor.log").open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [str(server_path()), "-m", model, "--host", "127.0.0.1", "--port", str(port), "-c", str(context * slots),
             "-np", str(slots), "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--no-ui", "--offline"],
            cwd=server_path().parent, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        for _ in range(180):
            if self.process.poll() is not None:
                sys.exit("model açılamadı: outputs/egitim/zor-motor.log")
            try:
                if httpx.get(self.url + "/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1)
        self.stop()
        sys.exit("model zamanında açılmadı")

    def stop(self) -> None:
        self.process.terminate()

    def ask(self, messages: list[dict], tokens: int, temperature: float = 0.0, seed: int = 0) -> tuple[str, bool, int]:
        """(text, finished, number of tokens)"""
        reply = httpx.post(self.url + "/completion", timeout=600, json={
            "prompt": prompt_text(messages, False), "n_predict": tokens, "temperature": temperature, "top_p": 0.9,
            "seed": seed, "stop": ["<|im_end|>"], "cache_prompt": False})
        reply.raise_for_status()
        data = reply.json()
        return data["content"].strip(), data.get("stop_type") != "limit", data.get("tokens_predicted", 0)


WORDS = {w: str(n) for n, pair in enumerate(("zero sıfır", "one bir", "two iki", "three üç", "four dört", "five beş",
         "six altı", "seven yedi", "eight sekiz", "nine dokuz", "ten on", "eleven", "twelve")) for w in pair.split()}
WORDS |= {"twice": "2", "double": "2", "both": "2", "third": "3", "triple": "3", "half": "2"}


# English condition → what its Turkish has to contain. Written after reading 100 translations: the formulas were
# right but "nonnegative" had become "sıfırdan büyük olmayan" and "single-digit" "iki basamaklı".
TERMS = {re.compile(a, re.I): re.compile(b, re.I) for a, b in {
    r"\bnon-?negative\b": r"negatif olmayan|sıfırdan küçük olmayan|sıfır veya pozitif",
    r"\bsingle[- ]digit|\bone-digit": r"tek basamaklı|bir basamaklı|rakam", r"\b(?:two|2)-digit": r"(?:iki|2) basamaklı",
    r"\b(?:three|3)-digit": r"(?:üç|3) basamaklı", r"\b(?:four|4)-digit": r"(?:dört|4) basamaklı",
    r"\bobtuse\b": "geniş", r"\bacute\b": r"\bdar\b", r"\bsupplementary\b": "bütünler", r"\bcomplementary\b": "tümler",
    r"\bat least\b": r"en az|\baz\b", r"\bat most\b": r"en çok|en fazla|fazla", r"\bpositive\b": "pozitif",
    r"\bdistinct\b": "farklı", r"\bconsecutive\b": "ardışık|art arda|peş peşe", r"\bif and only if\b": "ancak ve ancak|yalnız",
    r"\bodd\b": r"\btek\b|tektir|tek[ ,.']", r"\beven\b(?! if| though|ly)": "çift", r"\bprime\b": "asal", r"\bmultiple\b": r"kat",
}.items()}


def split_math(text: str) -> tuple[Counter, set, Counter, set]:
    """What a translation has to keep: symbols of the longer formulas, single letters, numbers; and number words.

    Formulas are compared by their symbols and not one by one, because a translation may join "$a$, $b$" or put
    another pair of signs around an equation. A letter alone may be repeated as Turkish grammar needs.
    """
    symbols, letters, numbers = Counter(), set(), []
    for match in MATH.finditer(text):
        body = re.sub(r"\\(?:text|mbox|textbf|mathrm)\{(?:[^{}]|\{[^{}]*\})*\}|\\(?:begin|end)\{(?:align|equation|gather)\*?\}"
                      r"|\\[,!;$%\[\]()]|\\[dt](?=frac)|\\(?:left|right|qquad|quad|dots|ldots|cdots)(?![a-z])|[\s$.&]", " ", match.group())
        numbers += re.findall(r"\d+", body)
        for part in re.split("[,;]", re.sub(r"[\d\s\\]", "", body)):
            if len(part) == 1 and part.isalpha():
                letters.add(part)
            else:
                symbols.update(part)
    outside = MATH.sub(" ", text)
    words = {WORDS[w] for w in re.findall(r"\w+", outside.lower()) if w in WORDS}
    words |= {n for w, n in WORDS.items() if re.search(rf"\b{w}", outside.lower())}
    return symbols, letters, Counter(numbers + re.findall(r"\d+", outside)), words


def translation_problem(source: str, target: str) -> str:
    if OTHER_SCRIPT.search(target):
        return "yabancı yazı"
    symbols, letters, numbers, words = split_math(source)
    symbols2, letters2, numbers2, words2 = split_math(target)
    if symbols != symbols2 or letters ^ letters2:
        return "formül değişti"
    # "five balls" may become "5 top" and the other way round; no other number may come or go
    if set(numbers - numbers2) - words2 or set(numbers2 - numbers) - words:
        return "sayı değişti"
    if not 0.5 <= len(target) / len(source) <= 1.9:
        return "uzunluk"
    if len(re.findall(r"\b(?:the|and|what|find|is|of|how|many|itself|such|that|with)\b", MATH.sub(" ", target), re.I)) > 1:
        return "İngilizce kaldı"
    for term, needed in TERMS.items():
        if term.search(MATH.sub(" ", source)) and not needed.search(target):
            return "anlam değişti"
    return ""


def candidates(seed: int) -> list[dict]:
    """Usable questions, ordered so that every prefix has the wanted mix of difficulty and topic."""
    texts, signatures = evaluation_items()
    groups: dict[int, dict[str, list[dict]]] = {level: {} for level in LEVELS}
    for number, line in enumerate((OUT / "math-train.jsonl").read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        gold, level = last_boxed(row["solution"]), row["level"].split()[-1]
        level = int(level) if level.isdigit() else 0
        text = row["problem"].strip()
        if (level not in LEVELS or not gold or len(gold) > 60 or len(text) > 900 or FIGURE.search(text)
                or plain(text) in texts or signature(text, gold) in signatures):
            continue
        groups[level].setdefault(row["type"], []).append(
            {"id": f"math-train-{number}", "level": level, "type": row["type"], "source": text, "gold": gold})
    rng, order = random.Random(seed), []
    for level, topics in groups.items():
        for rows in topics.values():
            rng.shuffle(rows)
        turn = [r for i in range(max(map(len, topics.values()))) for r in (t[i] for t in topics.values() if i < len(t))]
        order += [((i + 0.5) / LEVELS[level], r["id"], r) for i, r in enumerate(turn)]
    return [row for *_, row in sorted(order, key=lambda x: x[:2])]


_checking = threading.Lock()


def right(row: dict, answer: str | None, text: str) -> bool:
    with _checking:        # SymPy keeps global state
        return verify(row["gold"], answer, lang="tr", question=row["text"], solution=text).status == "correct"


def ollama(model: str, prompt: str, temperature: float, seed: int) -> str:
    reply = httpx.post("http://127.0.0.1:11434/api/chat", timeout=600, json={
        "model": model, "stream": False, "think": False, "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "seed": seed, "num_ctx": 2560, "num_predict": 900}})
    reply.raise_for_status()
    return reply.json()["message"]["content"].strip()


def translate(rows: list[dict], path: Path, model: str) -> None:
    done, start = Counter(), time.perf_counter()
    for n, row in enumerate(rows, 1):
        for attempt in range(2):
            text = ollama(model, TRANSLATE.replace("{question}", row["source"]), 0.5 * attempt, attempt)
            text = re.sub(r"^\s*(?:\*\*)?(?:Soru|Çeviri)(?:\*\*)?\s*:\s*(?:\*\*)?\s*", "", text)
            problem = translation_problem(row["source"], text)
            if not problem:
                break
        write(path, [{**row, "text": text, "problem": problem, "translator": model}], "a")
        done[problem or "tamam"] += 1
        if n % 50 == 0 or n == len(rows):
            print(f"{time.strftime('%H:%M')} çeviri {n}/{len(rows)}: {dict(done)}, {(time.perf_counter() - start) / n:.1f} sn/soru", flush=True)
    httpx.post("http://127.0.0.1:11434/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)


def work(server: Server, row: dict, tries: int) -> dict:
    row, start = {**row, "cot": None, "pot": None, "tries": {"cot": 0, "pot": 0}}, time.perf_counter()
    used = solve(server, row, tries)
    return {**row, "tokens": used, "seconds": round(time.perf_counter() - start, 1)}


def solve(server: Server, row: dict, tries: int) -> int:
    """Fill row["cot"] and row["pot"] with the first right solution of each kind; the tokens spent."""
    used = 0
    for strategy in ("cot", "pot"):
        question = protect_numbers(row["text"])[0] if strategy == "pot" else row["text"]
        for attempt in range(tries):
            text, finished, n = server.ask(build_messages(question, strategy, "tr"), 1400 if strategy == "cot" else 700,
                                           0.7 if attempt else 0.0, attempt)
            used, row["tries"][strategy] = used + n, attempt + 1
            if not finished or OTHER_SCRIPT.search(text):
                continue
            if strategy == "pot":
                code = extract_code(text)
                if not code:
                    continue
                code = repair_names(code)[0]
                answer, text = program_answer(run_code(code))[0], f"```python\n{code}\n```"
            elif text.count("\\boxed") == 1:
                answer = extract_answer(text).answer
            else:
                continue
            if right(row, answer, text):
                row[strategy] = text
                break
    return used


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def solve_all(source: Path, record: Path, slots: int, context: int, tries: int, model: str) -> None:
    done = read(record)
    seen = {r["id"] for r in done}
    todo = [r for r in read(source) if not r["problem"] and r["id"] not in seen]
    print(f"{len(todo)} soru çözülecek, {len(seen)} tanesi hazır", flush=True)
    if not todo:
        return
    server, start = Server(model, slots, context), time.perf_counter()
    try:
        with ThreadPoolExecutor(slots) as pool:
            jobs = [pool.submit(work, server, row, tries) for row in todo]
            try:
                for n, job in enumerate(as_completed(jobs), 1):
                    done.append(job.result())
                    write(record, [done[-1]], "a")
                    if n % 20 == 0 or n == len(todo):
                        new, took = done[len(seen):], time.perf_counter() - start
                        print(f"{time.strftime('%H:%M')} {n}/{len(todo)}: "
                              f"adım adım {sum(bool(r['cot']) for r in new)}, program {sum(bool(r['pot']) for r in new)}; "
                              f"{took / n:.1f} sn/soru, {sum(r['tokens'] for r in new) / took:.0f} token/sn", flush=True)
            except BaseException:
                for job in jobs:
                    job.cancel()
                raise
    finally:
        server.stop()


def measure(record: Path, model: str, name: str, slots: int, context: int) -> None:
    """One greedy try of a model on questions kept out of the training; the same check decides for every model."""
    # a translation that no solution of the 8B model fits may be wrong, so those questions are left out
    rows = [r for r in read(record) if (r["cot"] or r["pot"]) and not translation_problem(r["source"], r["text"])]
    server = Server(model, slots, context)

    def one(row: dict) -> dict:
        row = {**row, "cot": None, "pot": None, "tries": {"cot": 0, "pot": 0}}
        solve(server, row, 1)
        return {"id": row["id"], "level": row["level"], "cot": bool(row["cot"]), "pot": bool(row["pot"])}

    try:
        with ThreadPoolExecutor(slots) as pool:
            result = list(pool.map(one, rows))
    finally:
        server.stop()
    write(OUT / f"zor-olcum-{name}.jsonl", result)
    print(name, len(result), "soru; adım adım", sum(r["cot"] for r in result), "program", sum(r["pot"] for r in result), flush=True)


def only_prints(code: str) -> bool:
    """Program hesap yapmadan bilinen bir sayıyı mı yazdırıyor? (tahmini öğretmesin diye eğitime girmez)"""
    prints = re.findall(r"(?m)^[ \t]*print\((.*)\)[ \t]*(?:#.*)?$", code)
    return bool(prints) and all(re.fullmatch(r"""\s*["']?-?[\d./]+["']?\s*""", p) for p in prints)


def build(record: Path) -> None:
    rows = [r for r in read(record) if not translation_problem(r["source"], r["text"])]
    for strategy in ("cot", "pot"):
        kept = [r for r in rows if r[strategy] and not (strategy == "pot" and only_prints(r["pot"]))]
        write(OUT / f"zor-{strategy}.jsonl", [example(f"zor-{strategy}", r["text"], strategy, r[strategy], r["id"]) for r in kept])
        print(strategy, len(kept), "örnek; seviye", dict(sorted(Counter(r["level"] for r in kept).items())),
              "konu", dict(Counter(r["type"] for r in kept)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Zor sorulardan eğitim örneği üret")
    parser.add_argument("part", choices=["translate", "solve", "build", "measure"])
    parser.add_argument("--set", default="zor", help="dosya adlarının başı (ölçüm için ayrılanlar: zor-olcum)")
    parser.add_argument("--count", type=int, default=1500, help="çevrilecek soru sayısı")
    parser.add_argument("--skip", type=int, default=0, help="baştan atlanacak soru")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--translator", default="gemma4:e4b-it-qat")
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--slots", type=int, default=4)
    parser.add_argument("--context", type=int, default=2816, help="bir cevap için pencere")
    parser.add_argument("--model", help="çözen modelin GGUF dosyası; verilmezse Ollama'nın indirdiği Qwen3 8B")
    parser.add_argument("--name", help="ölçümde modelin adı")
    args = parser.parse_args()
    texts, record = OUT / f"{args.set}-ceviri.jsonl", OUT / f"{args.set}-kayit.jsonl"
    if args.part == "translate":
        seen = {r["id"] for r in read(texts)}
        translate([r for r in candidates(args.seed)[args.skip:args.skip + args.count] if r["id"] not in seen],
                  texts, args.translator)
    elif args.part == "build":
        build(record)
    else:
        model = args.model
        if not model:
            shown = httpx.post("http://127.0.0.1:11434/api/show", json={"model": "qwen3:8b"}, timeout=30).json()["modelfile"]
            model = re.search(r"(?m)^FROM (.+)$", shown).group(1).strip()
        if args.part == "measure":
            measure(record, model, args.name, args.slots, args.context)
        else:
            solve_all(texts, record, args.slots, args.context, args.tries, model)


if __name__ == "__main__":
    main()
