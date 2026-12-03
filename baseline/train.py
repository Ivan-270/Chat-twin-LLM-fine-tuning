"""
Обучение символьного GPT с нуля на corpus_train.txt / corpus_val.txt.

    python baseline/train.py --preset small      # ~3 млн параметров
    python baseline/train.py --preset medium     # ~11 млн параметров

Чекпоинт с лучшим val loss -> baseline/out/<preset>/ckpt.pt, лог -> log.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import torch

from model import GPT, GPTConfig

PRESETS = {
    "tiny":   dict(n_layer=2, n_head=2, n_embd=64,  block_size=64,  batch_size=16, max_iters=200,  eval_interval=50),
    "small":  dict(n_layer=4, n_head=4, n_embd=256, block_size=256, batch_size=64, max_iters=3000, eval_interval=250),
    "medium": dict(n_layer=6, n_head=6, n_embd=384, block_size=256, batch_size=64, max_iters=5000, eval_interval=250),
}

UNK = "⁇"


def build_vocab(text: str, min_freq: int) -> list[str]:
    counts = Counter(text)
    chars = sorted(c for c, n in counts.items() if n >= min_freq and c != UNK)
    return [UNK] + chars


def encode(text: str, stoi: dict[str, int]) -> torch.Tensor:
    unk = stoi[UNK]
    return torch.tensor([stoi.get(c, unk) for c in text], dtype=torch.long)


def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--min-char-freq", type=int, default=5)
    p.add_argument("--max-iters", type=int, default=None, help="переопределить число шагов из пресета")
    p.add_argument("--patience", type=int, default=4,
                   help="остановиться, если val loss не улучшался столько оценок подряд (early stopping)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    hp = dict(PRESETS[args.preset])
    if args.max_iters:
        hp["max_iters"] = args.max_iters
    out_dir = args.out or Path("baseline/out") / args.preset
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = get_device()

    train_text = (args.data / "corpus_train.txt").read_text(encoding="utf-8")
    val_text = (args.data / "corpus_val.txt").read_text(encoding="utf-8")
    vocab = build_vocab(train_text, args.min_char_freq)
    stoi = {c: i for i, c in enumerate(vocab)}
    train_data, val_data = encode(train_text, stoi), encode(val_text, stoi)

    cfg = GPTConfig(vocab_size=len(vocab), block_size=hp["block_size"], n_layer=hp["n_layer"],
                    n_head=hp["n_head"], n_embd=hp["n_embd"], dropout=args.dropout)
    model = GPT(cfg).to(device)
    n_params = model.num_params()

    print(f"Устройство: {device}")
    print(f"Словарь: {len(vocab)} символов")
    print(f"Train: {len(train_data):,} символов | Val: {len(val_data):,} символов")
    print(f"Параметров: {n_params / 1e6:.2f} M")
    print(f"Токенов на параметр: {len(train_data) / n_params:.2f} "
          f"(Chinchilla-оптимум ≈ 20 → данных {'мало' if len(train_data) / n_params < 20 else 'достаточно'})")

    def get_batch(split: str):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - cfg.block_size - 1, (hp["batch_size"],))
        x = torch.stack([data[i:i + cfg.block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + cfg.block_size] for i in ix])
        return x.to(device), y.to(device)

    @torch.no_grad()
    def estimate_loss(eval_iters: int = 50) -> dict[str, float]:
        model.eval()
        out = {}
        for split in ("train", "val"):
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                _, loss = model(*get_batch(split))
                losses[k] = loss.item()
            out[split] = losses.mean().item()
        model.train()
        return out

    # LayerNorm и bias исключены из weight decay.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.99))
    warmup = max(1, hp["max_iters"] // 20)

    def lr_at(it: int) -> float:
        if it < warmup:
            return args.lr * (it + 1) / warmup
        progress = (it - warmup) / max(1, hp["max_iters"] - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    log_f = (out_dir / "log.csv").open("w", newline="")
    log = csv.writer(log_f)
    log.writerow(["iter", "train_loss", "val_loss", "val_bpc", "lr", "elapsed_s"])

    best_val, bad_evals = float("inf"), 0
    t0 = time.time()
    for it in range(hp["max_iters"] + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(it)

        if it % hp["eval_interval"] == 0 or it == hp["max_iters"]:
            losses = estimate_loss()
            bpc = losses["val"] / math.log(2)
            elapsed = time.time() - t0
            log.writerow([it, f"{losses['train']:.4f}", f"{losses['val']:.4f}", f"{bpc:.4f}",
                          f"{lr_at(it):.2e}", f"{elapsed:.0f}"])
            log_f.flush()
            gap = losses["val"] - losses["train"]
            mark = ""
            if losses["val"] < best_val:
                best_val, bad_evals = losses["val"], 0
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "vocab": vocab,
                            "iter": it, "val_loss": best_val}, out_dir / "ckpt.pt")
                mark = " ✓ сохранено"
            else:
                bad_evals += 1
            print(f"iter {it:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| gap {gap:+.3f} | bpc {bpc:.3f} | {elapsed:5.0f}s{mark}")
            if bad_evals >= args.patience:
                print(f"Val loss не улучшался {args.patience} оценки подряд — модель переобучается, останавливаемся.")
                break

        if it == hp["max_iters"]:
            break
        _, loss = model(*get_batch("train"))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    log_f.close()
    summary = {"preset": args.preset, "params_M": round(n_params / 1e6, 2), "vocab": len(vocab),
               "train_chars": len(train_data), "best_val_loss": round(best_val, 4),
               "best_val_bpc": round(best_val / math.log(2), 4), "minutes": round((time.time() - t0) / 60, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nЛучший val loss: {best_val:.3f} ({best_val / math.log(2):.3f} bpc). Чекпоинт: {out_dir / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
