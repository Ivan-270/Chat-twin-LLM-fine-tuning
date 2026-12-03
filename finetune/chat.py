"""
Чат с дообученной моделью. Вы пишете за друга, модель отвечает за вас.

    python finetune/chat.py                                   # с адаптером
    python finetune/chat.py --no-adapter                      # исходная модель — для сравнения
    python finetune/chat.py --adapter adapters/qwen3-4b-r16/0000500_adapters.safetensors

Несколько сообщений подряд от вас можно отправить, разделив их " // ":
    friend> ты где // але // ну ответь
"""

from __future__ import annotations

import argparse
import re
import shutil
import tempfile
from pathlib import Path

from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler

SYSTEM = "Ты переписываешься в Telegram со своим лучшим другом. Отвечай в своём обычном стиле."
THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def build_prompt(tok, messages: list[dict]) -> str:
    """
    Промпт для генерации, совпадающий с тем, что модель видела при обучении.

    Шаблон Qwen3 при обучении вставляет перед последним ответом ассистента пустой
    блок "<think>\\n\\n</think>\\n\\n", а при генерации (add_generation_prompt) — нет.
    Поэтому модель привыкла начинать ответ с этого блока. Находим этот "хвост"
    автоматически и дописываем его в промпт сами — тогда модель сразу пишет ответ.
    """
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    marker = "⁣MARKER⁣"
    probe = messages + [{"role": "assistant", "content": marker}]
    full = tok.apply_chat_template(probe, tokenize=False)
    if full.startswith(prompt) and marker in full:
        prompt += full[len(prompt): full.index(marker)]
    return prompt


def clean_reply(text: str) -> str:
    """Страховка: вырезаем блок <think>…</think>, если модель всё же его сгенерировала."""
    return THINK_RE.sub("", text).replace("<think>", "").replace("</think>", "").strip()


def load_model(model: str, adapter: Path | None):
    if adapter is None:
        return load(model)
    if adapter.is_file():
        # MLX загружает веса вместе с конфигурацией из каталога.
        tmp = Path(tempfile.mkdtemp())
        shutil.copy(adapter.parent / "adapter_config.json", tmp)
        shutil.copy(adapter, tmp / "adapters.safetensors")
        adapter = tmp
    return load(model, adapter_path=str(adapter))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlx-community/Qwen3-4B-Instruct-2507-4bit")
    p.add_argument("--adapter", type=Path, default=Path("adapters/qwen3-4b-r16"))
    p.add_argument("--no-adapter", action="store_true")
    p.add_argument("--temp", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--repetition-penalty", type=float, default=1.1)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--history", type=int, default=12, help="сколько последних реплик держать в контексте")
    args = p.parse_args()

    model, tok = load_model(args.model, None if args.no_adapter else args.adapter)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    processors = make_logits_processors(repetition_penalty=args.repetition_penalty)

    history: list[dict] = []
    print("Вы пишете за друга. Пустая строка — выход, /reset — очистить историю.\n")
    while True:
        try:
            msg = input("friend> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            break
        if msg == "/reset":
            history = []
            continue

        history.append({"role": "user", "content": "\n".join(s.strip() for s in msg.split("//"))})
        messages = [{"role": "system", "content": SYSTEM}] + history[-args.history:]
        prompt = build_prompt(tok, messages)

        reply = ""
        for chunk in stream_generate(model, tok, prompt, max_tokens=args.max_tokens,
                                     sampler=sampler, logits_processors=processors):
            reply += chunk.text
        reply = clean_reply(reply)
        for line in reply.split("\n"):
            if line.strip():
                print(f"me> {line}")
        print()
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
