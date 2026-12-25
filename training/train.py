"""QLoRA training of the local solver on verified Turkish solutions (8 GB GPU, separate environment).

The text is built exactly as Ollama's qwen3 template does for a non-thinking call, and only the reply
counts in the loss. Run with the training environment, not the project's:

    C:\\llmath_egitim\\venv\\Scripts\\python.exe training/train.py --base C:\\llmath_egitim\\qwen3-8b-4bit --out C:\\llmath_egitim\\lora
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "outputs" / "egitim"


def prompt_text(messages: list[dict]) -> str:
    system, user = messages[0]["content"], messages[1]["content"]
    return (f"<|im_start|>system\n\n{system}<|im_end|>\n<|im_start|>user\n{user} /no_think<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


def exact_decimals(reply: str) -> str:
    """Rational(0.85) → Rational('0.85'): the first goes through a binary float, a habit not worth teaching."""
    return re.sub(r"Rational\(\s*(-?\d+\.\d+)\s*\)", r"Rational('\1')", reply)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--files", nargs="+", default=["sablon", "gsm-pot", "gsm-cot"])
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--tight", action="store_true",
                        help="8B için: kelime tablosu RAM'de durur, örnekler birer birer işlenir (toplu boy yine 8)")
    parser.add_argument("--max-steps", type=int, default=-1, help="deneme için")
    args = parser.parse_args()

    from unsloth import FastLanguageModel   # first, so that it patches transformers
    import torch
    from transformers import Trainer, TrainingArguments

    model, tokenizer = FastLanguageModel.from_pretrained(args.base, max_seq_length=args.max_length,
                                                         load_in_4bit=True, dtype=None,
                                                         **({"device_map": {"": 0}, "offload_embedding": True} if args.tight else {}))
    model = FastLanguageModel.get_peft_model(
        model, r=args.rank, lora_alpha=args.rank, lora_dropout=0, bias="none", random_state=2026,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")

    rows, dropped, counts = [], 0, {}
    for name in args.files:
        path = DATA / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            messages = json.loads(line)["messages"]
            head = tokenizer(prompt_text(messages), add_special_tokens=False)["input_ids"]
            reply = tokenizer(exact_decimals(messages[2]["content"]) + "<|im_end|>", add_special_tokens=False)["input_ids"]
            if len(head) + len(reply) > args.max_length:
                dropped += 1
                continue
            rows.append({"input_ids": head + reply, "labels": [-100] * len(head) + reply})
            counts[name] = counts.get(name, 0) + 1
    random.Random(2026).shuffle(rows)
    held, rows = rows[:60], rows[60:]
    print(f"{len(rows)} örnek {counts}, uzun olduğu için atlanan {dropped}, izleme için ayrılan {len(held)}", flush=True)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(batch: list[dict]) -> dict:
        size = max(len(b["input_ids"]) for b in batch)
        fill = lambda key, value: torch.tensor([b[key] + [value] * (size - len(b[key])) for b in batch])
        return {"input_ids": fill("input_ids", pad), "labels": fill("labels", -100),
                "attention_mask": torch.tensor([[1] * len(b["input_ids"]) + [0] * (size - len(b["input_ids"])) for b in batch])}

    trainer = Trainer(
        model=model, train_dataset=rows, eval_dataset=held, data_collator=collate,
        args=TrainingArguments(
            output_dir=args.out + "-ara", per_device_train_batch_size=1 if args.tight else 2, per_device_eval_batch_size=1,
            gradient_accumulation_steps=8 if args.tight else 4, num_train_epochs=args.epochs, max_steps=args.max_steps,
            learning_rate=args.lr, warmup_steps=10, lr_scheduler_type="cosine", weight_decay=0.01,
            optim="adamw_8bit", bf16=True, logging_steps=10, eval_strategy="steps", eval_steps=100,
            save_strategy="steps", save_steps=100, save_total_limit=1, report_to="none", seed=2026,
            remove_unused_columns=False, dataloader_num_workers=0))
    resume = any(Path(args.out + "-ara").glob("checkpoint-*")) and args.max_steps < 0
    result = trainer.train(resume_from_checkpoint=resume)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    log = {"train": result.metrics, "history": trainer.state.log_history, "counts": counts, "args": vars(args),
           "peak_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
    (Path(args.out) / "egitim-kaydi.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("en yüksek ekran belleği", log["peak_gb"], "GB;", result.metrics, flush=True)


if __name__ == "__main__":
    main()
