"""
Для N диалогов из test.jsonl генерирует ответ исходной модели и дообученной
и кладёт рядом с реальным ответом. Результат — markdown-файл для просмотра глазами
(и заготовка для слепого теста на следующем шаге).

    python finetune/compare.py --n 30
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler

from chat import build_prompt, clean_reply, load_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    p.add_argument("--adapter", default="adapters/qwen3-4b-r16")
    p.add_argument("--data", type=Path, default=Path("data/processed/test.jsonl"))
    p.add_argument("--out", type=Path, default=Path("finetune/compare.md"))
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--context", type=int, default=4, help="сколько реплик контекста показывать в отчёте")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(l) for l in args.data.open(encoding="utf-8")]
    random.Random(args.seed).shuffle(rows)
    rows = rows[: args.n]

    sampler = make_sampler(temp=0.8, top_p=0.95)
    procs = make_logits_processors(repetition_penalty=1.1)

    results = {}
    for name, adapter in (("base", None), ("lora", args.adapter)):
        model, tok = load_model(args.model, Path(adapter)) if adapter else load(args.model)
        outs = []
        for i, r in enumerate(rows, 1):
            prompt = build_prompt(tok, r["messages"][:-1])
            outs.append(clean_reply(generate(model, tok, prompt, max_tokens=150, sampler=sampler,
                                             logits_processors=procs)))
            print(f"\r{name}: {i}/{len(rows)}", end="", flush=True)
        print()
        results[name] = outs
        del model

    with args.out.open("w", encoding="utf-8") as f:
        f.write("# Реальный ответ vs исходная модель vs LoRA\n\n")
        for i, r in enumerate(rows):
            f.write(f"## Диалог {i + 1}\n\n")
            for m in r["messages"][1:-1][-args.context:]:
                who = "friend" if m["role"] == "user" else "me"
                f.write(f"> **{who}:** " + m["content"].replace("\n", "<br>") + "\n>\n")
            f.write("\n| | ответ |\n|---|---|\n")
            for label, text in (("✅ реальный", r["messages"][-1]["content"]),
                                ("🤖 base", results["base"][i]), ("🎯 lora", results["lora"][i])):
                f.write(f"| {label} | {text.replace(chr(10), '<br>').replace('|', '/')} |\n")
            f.write("\n")
    print(f"Готово → {args.out}")


if __name__ == "__main__":
    main()
