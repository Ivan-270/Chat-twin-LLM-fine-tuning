"""
Датасет v2: контекст строится по структуре ответов (Reply), а не только по времени.

Для каждого сообщения бота M ищем "якорь" A — сообщение друга, на которое M отвечает:
  * M — явный ответ (reply_to) на сообщение друга      -> A = это сообщение            [kind=reply]
  * M без reply_to, но прямо перед ним (≤ reply_gap)
    стоит сообщение друга                               -> A = предыдущее сообщение    [kind=timeline]
  * иначе M начинает новую тему                         -> пример пропускаем

Контекст = цепочка ответов, ведущая к A (A.reply_to -> ...), + несколько сообщений перед A.
Всё, что было написано МЕЖДУ A и M (параллельные темы), в контекст не попадает.

Цель = M + короткие продолжения бота (≤ followup_gap после M, без своего reply_to
на что-то другое).

    python3 -m preprocessing.prepare_replies data/raw/result_v2.json --bot me
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path

from .prepare_data import Msg, Turn, merge_into_turns, parse_message, write_jsonl

# Стикеры считаются содержательными якорями.
MEDIA_ONLY_RE = re.compile(r"^(?:\s*<(?!стикер)[^<>]{1,30}>\s*)+$")

SYSTEM_PROMPT = "Ты переписываешься в Telegram со своим лучшим другом. Отвечай в своём обычном стиле."


def is_media_only(m: Msg) -> bool:
    return bool(MEDIA_ONLY_RE.match(m.text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", type=Path)
    p.add_argument("--bot", required=True, help="автор, за которого говорит бот (me / friend)")
    p.add_argument("--out", type=Path, default=Path("data/processed_v2"))
    p.add_argument("--reply-gap-min", type=float, default=10,
                   help="сообщение без Reply считается ответом, если сообщение друга было не раньше")
    p.add_argument("--followup-gap-min", type=float, default=2,
                   help="продолжения бота в пределах этого времени приклеиваются к ответу")
    p.add_argument("--window", type=int, default=8, help="сколько сообщений перед якорем брать в контекст")
    p.add_argument("--window-gap-min", type=float, default=60,
                   help="сообщения старше этого (относительно якоря) в окно не берём")
    p.add_argument("--max-hops", type=int, default=4, help="глубина цепочки ответов")
    p.add_argument("--max-chars", type=int, default=2500)
    p.add_argument("--mode", choices=["all", "reply"], default="all",
                   help="reply — только явные ответы (самые чистые пары)")
    p.add_argument("--keep-media-anchor", action="store_true",
                   help="не выкидывать примеры, где якорь — только фото/голосовое/ссылка/пересылка")
    p.add_argument("--valid-frac", type=float, default=0.05)
    p.add_argument("--test-frac", type=float, default=0.05)
    args = p.parse_args()

    data = json.loads(args.export.read_text(encoding="utf-8"))
    raw = data["messages"] if isinstance(data, dict) else data
    msgs = [m for m in (parse_message(r, keep_media=True, replacements={}) for r in raw) if m]
    msgs.sort(key=lambda m: (m.ts, m.id))
    by_id = {m.id: m for m in msgs}
    pos = {m.id: i for i, m in enumerate(msgs)}
    if args.bot not in {m.author for m in msgs}:
        raise SystemExit(f"Автор {args.bot!r} не найден")
    if not any(m.reply_to for m in msgs):
        raise SystemExit("В файле нет reply_to_message_id. Пересоберите экспорт через preprocessing.html_to_json.")

    reply_gap = timedelta(minutes=args.reply_gap_min)
    followup_gap = timedelta(minutes=args.followup_gap_min)
    window_gap = timedelta(minutes=args.window_gap_min)

    def chain(anchor: Msg) -> list[Msg]:
        """Предки якоря по цепочке Reply: на что отвечал A, на что отвечало то сообщение, ..."""
        out, cur = [], anchor
        for _ in range(args.max_hops):
            if cur.reply_to is None or cur.reply_to not in by_id:
                break
            cur = by_id[cur.reply_to]
            out.append(cur)
        return out

    def context_for(anchor: Msg) -> list[Msg]:
        i = pos[anchor.id]
        window = [m for m in msgs[max(0, i - args.window):i] if anchor.ts - m.ts <= window_gap]
        ctx = {m.id: m for m in window + chain(anchor)}
        ctx[anchor.id] = anchor
        return sorted(ctx.values(), key=lambda m: (m.ts, m.id))

    stats = Counter()
    examples: list[tuple] = []  # Время ответа, тип якоря, реплики.
    consumed: set[int] = set()

    for i, m in enumerate(msgs):
        if m.author != args.bot or m.id in consumed:
            continue
        stats["сообщений бота"] += 1

        if m.reply_to is not None and m.reply_to in by_id:
            anchor, kind = by_id[m.reply_to], "reply"
            if anchor.author == args.bot:
                stats["пропущено: ответ самому себе"] += 1
                continue
        elif args.mode == "all" and i > 0 and msgs[i - 1].author != args.bot \
                and m.ts - msgs[i - 1].ts <= reply_gap:
            anchor, kind = msgs[i - 1], "timeline"
        else:
            stats["пропущено: начало новой темы" if args.mode == "all" else "пропущено: не Reply"] += 1
            continue

        if not args.keep_media_anchor and is_media_only(anchor):
            stats["пропущено: якорь — только медиа"] += 1
            continue

        target = [m]
        for j in range(i + 1, len(msgs)):
            nxt = msgs[j]
            if nxt.author != args.bot or nxt.ts - target[-1].ts > followup_gap:
                break
            if nxt.reply_to is not None and nxt.reply_to != anchor.id:
                break  # Ответ на другой якорь станет отдельным примером.
            target.append(nxt)
            consumed.add(nxt.id)
        target_text = "\n".join(t.text for t in target)
        if all(is_media_only(t) for t in target):
            stats["пропущено: ответ — только медиа"] += 1
            continue

        turns: list[Turn] = merge_into_turns(context_for(anchor))
        while turns and turns[0].author == args.bot:  # После system должен идти user.
            turns.pop(0)
        total = len(target_text)
        kept: list[Turn] = []
        for t in reversed(turns):
            if total + len(t.text) > args.max_chars:
                break
            kept.insert(0, t)
            total += len(t.text)
        while kept and kept[0].author == args.bot:
            kept.pop(0)
        if not kept:
            stats["пропущено: пустой контекст"] += 1
            continue

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": "assistant" if t.author == args.bot else "user", "content": t.text} for t in kept]
        messages.append({"role": "assistant", "content": target_text})
        examples.append((m.ts, kind, messages))
        stats[f"примеров: {kind}"] += 1

    examples.sort(key=lambda e: e[0])
    n = len(examples)
    n_test, n_valid = max(1, int(n * args.test_frac)), max(1, int(n * args.valid_frac))
    splits = {
        "train": examples[: n - n_valid - n_test],
        "valid": examples[n - n_valid - n_test: n - n_test],
        "test": examples[n - n_test:],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, ex in splits.items():
        rows = [{"messages": e[2]} for e in ex]
        if name == "train":
            random.Random(42).shuffle(rows)
        write_jsonl(args.out / f"{name}.jsonl", rows)

    ctx_lens = [len(e[2]) - 2 for e in examples]
    summary = {
        **{k: v for k, v in sorted(stats.items())},
        "train / valid / test": [len(v) for v in splits.values()],
        "реплик контекста, в среднем": round(sum(ctx_lens) / max(1, n), 2),
        "период test": f"{splits['test'][0][0]:%Y-%m-%d} — {splits['test'][-1][0]:%Y-%m-%d}" if n else "-",
    }
    (args.out / "stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    with (args.out / "preview.txt").open("w", encoding="utf-8") as f:
        for _, kind, ms in random.Random(0).sample(splits["train"], min(10, len(splits["train"]))):
            f.write(f"[{kind}]\n")
            for msg in ms[1:]:
                who = "🤖 BOT " if msg["role"] == "assistant" else "👤 USER"
                f.write(f"{who}: {msg['content']}\n")
            f.write("\n" + "=" * 60 + "\n\n")

    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\nГотово → {args.out}/ (train/valid/test.jsonl, stats.json, preview.txt)")


if __name__ == "__main__":
    main()
