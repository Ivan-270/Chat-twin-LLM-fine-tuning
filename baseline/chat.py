"""
Ручное тестирование обученной модели. Вы пишете за собеседника, модель отвечает за бота.

    python baseline/chat.py --ckpt baseline/out/small/ckpt.pt
    python baseline/chat.py --ckpt baseline/out/small/ckpt.pt --sample   # свободная генерация диалога
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import torch

from model import GPT, GPTConfig
from train import UNK, get_device

# Граница реплики, включая искажённые имена собеседников.
SPEAKER_RE = re.compile(r"\n\s*\w{1,10}:")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("baseline/out/small/ckpt.pt"))
    p.add_argument("--bot", default="me", help="за кого говорит модель")
    p.add_argument("--user", default="friend", help="за кого пишете вы")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--max-len", type=int, default=300)
    p.add_argument("--sample", action="store_true", help="сгенерировать кусок диалога целиком и выйти")
    args = p.parse_args()

    device = get_device()
    ck = torch.load(args.ckpt, map_location=device)
    model = GPT(GPTConfig(**ck["config"])).to(device).eval()
    model.load_state_dict(ck["model"])
    vocab = ck["vocab"]
    stoi = {c: i for i, c in enumerate(vocab)}
    enc = lambda s: [stoi.get(c, stoi[UNK]) for c in s]
    dec = lambda ids: "".join(vocab[i] for i in ids)
    print(f"Модель: iter {ck['iter']}, val loss {ck['val_loss']:.3f}, устройство {device}")

    if args.sample:
        start = torch.tensor([enc(f"{args.user}: ")], device=device)
        out = model.generate(start, 1000, args.temperature, args.top_k)
        print(dec(out[0].tolist()))
        return

    user_tag, bot_tag = f"\n{args.user}:", f"\n{args.bot}:"
    history = ""
    print(f"Вы пишете за '{args.user}'. Пустая строка — выход, /reset — очистить историю.\n")
    while True:
        try:
            msg = input(f"{args.user}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            break
        if msg == "/reset":
            history = ""
            continue

        history += f"{user_tag.lstrip()} {msg}{bot_tag} "
        prompt_ids = enc(history)
        n_prompt = len(prompt_ids)

        def stop(idx):
            tail = dec(idx[0, n_prompt:].tolist())
            return bool(SPEAKER_RE.search(tail)) or "\n\n" in tail

        out = model.generate(torch.tensor([prompt_ids], device=device), args.max_len,
                             args.temperature, args.top_k, stop_fn=stop)
        reply = dec(out[0, n_prompt:].tolist())
        reply = SPEAKER_RE.split(reply)[0].split("\n\n")[0].strip()
        print(f"{args.bot}> {reply}\n")
        history += reply + "\n"
        history = history[-ck["config"]["block_size"] * 4:]


if __name__ == "__main__":
    main()
