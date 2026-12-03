"""
Подготовка JSON-экспорта Telegram для дообучения.

Пайплайн:
  1. парсинг сообщений + нормализация текста (ссылки, медиа, перс. данные)
  2. разбиение переписки на сессии (отдельные разговоры) по паузам
  3. склейка подряд идущих сообщений одного автора в одну "реплику"
  4. разбиение сессий на train / valid / test ПО ВРЕМЕНИ (без утечки)
  5. нарезка скользящим окном в chat-формат (jsonl) для mlx-lm
  6. сырой корпус corpus.txt для baseline-модели "с нуля"
  7. статистика стиля (пригодится для оценки на шаге 4)

Только стандартная библиотека Python, ничего ставить не нужно.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

MEDIA_PLACEHOLDERS = {
    "voice_message": "<голосовое>",
    "video_message": "<кружок>",
    "video_file": "<видео>",
    "animation": "<гифка>",
    "audio_file": "<аудио>",
}

URL_RE = re.compile(r"(https?://\S+|www\.\S+|t\.me/\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+7|8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[\s\-]?){3}\d{4}(?!\d)")


@dataclass
class Msg:
    ts: datetime
    author: str
    text: str
    is_sticker: bool = False
    id: int = 0
    reply_to: int | None = None


@dataclass
class Turn:
    """Несколько подряд идущих сообщений одного автора."""
    author: str
    start: datetime
    end: datetime
    parts: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        # Переносы сохраняют границы исходных сообщений.
        return "\n".join(self.parts)


def flatten_text(raw) -> str:
    """В Telegram-экспорте text — либо строка, либо список строк и объектов-сущностей."""
    if isinstance(raw, str):
        return raw
    out = []
    for piece in raw:
        if isinstance(piece, str):
            out.append(piece)
        elif piece.get("type") == "link":
            out.append("<ссылка>")
        elif piece.get("type") in ("email",):
            out.append("<email>")
        elif piece.get("type") in ("phone",):
            out.append("<телефон>")
        else:
            out.append(piece.get("text", ""))
    return "".join(out)


def anonymize(text: str, replacements: dict[str, str]) -> str:
    text = URL_RE.sub("<ссылка>", text)
    text = EMAIL_RE.sub("<email>", text)
    text = CARD_RE.sub("<номер карты>", text)
    text = PHONE_RE.sub("<телефон>", text)
    for src, dst in replacements.items():
        text = re.sub(re.escape(src), dst, text, flags=re.IGNORECASE)
    return text


def parse_message(m: dict, keep_media: bool, replacements: dict[str, str]) -> Msg | None:
    if m.get("type") != "message":
        return None

    author = m.get("from") or m.get("from_id") or "unknown"
    ts = datetime.fromtimestamp(int(m["date_unixtime"])) if "date_unixtime" in m \
        else datetime.fromisoformat(m["date"])

    text = anonymize(flatten_text(m.get("text", "")).strip(), replacements)

    if m.get("forwarded_from"):
        # Сохраняем факт пересылки без чужого текста.
        text = "<пересланное сообщение>"

    media = None
    is_sticker = False
    if m.get("media_type") == "sticker":
        emoji = m.get("sticker_emoji", "")
        media = f"<стикер {emoji}>".replace(" >", ">")
        is_sticker = True
    elif m.get("media_type") in MEDIA_PLACEHOLDERS:
        media = MEDIA_PLACEHOLDERS[m["media_type"]]
    elif "photo" in m:
        media = "<фото>"
    elif "file" in m:
        media = "<файл>"
    elif "poll" in m:
        media = "<опрос>"
    elif "location_information" in m:
        media = "<геолокация>"
    elif "contact_information" in m:
        media = "<контакт>"

    if media:
        if text:
            text = f"{media} {text}"
        elif is_sticker or keep_media:
            text = media  # Стикеры сохраняются как маркер стиля.
        else:
            return None

    if not text:
        return None
    return Msg(ts=ts, author=str(author), text=text, is_sticker=is_sticker,
               id=m.get("id", 0), reply_to=m.get("reply_to_message_id"))


def split_sessions(msgs: list[Msg], session_gap: timedelta) -> list[list[Msg]]:
    sessions: list[list[Msg]] = []
    for m in msgs:
        if sessions and m.ts - sessions[-1][-1].ts <= session_gap:
            sessions[-1].append(m)
        else:
            sessions.append([m])
    return sessions


def merge_into_turns(session: list[Msg]) -> list[Turn]:
    """Внутри сессии склеиваем все подряд идущие сообщения одного автора.
    Так роли user/assistant строго чередуются — этого требуют chat-шаблоны моделей."""
    turns: list[Turn] = []
    for m in session:
        if turns and turns[-1].author == m.author:
            turns[-1].parts.append(m.text)
            turns[-1].end = m.ts
        else:
            turns.append(Turn(author=m.author, start=m.ts, end=m.ts, parts=[m.text]))
    return turns


def build_examples(
    sessions: list[list[Turn]],
    bot: str,
    system_prompt: str,
    max_turns: int,
    max_chars: int,
) -> list[dict]:
    """
    Для каждой реплики бота внутри сессии делаем пример:
    [system, ...до max_turns предыдущих реплик..., реплика бота].
    Реплики бота -> role=assistant, собеседника -> role=user.
    """
    examples = []
    for sess in sessions:
        for i, turn in enumerate(sess):
            if turn.author != bot or i == 0:
                continue

            ctx: list[Turn] = []
            total = len(turn.text)
            for prev in reversed(sess[max(0, i - max_turns):i]):
                if total + len(prev.text) > max_chars:
                    break
                ctx.insert(0, prev)
                total += len(prev.text)

            # Контекст после system должен начинаться с user.
            while ctx and ctx[0].author == bot:
                ctx.pop(0)
            if not ctx:
                continue

            messages = [{"role": "system", "content": system_prompt}]
            for t in ctx + [turn]:
                role = "assistant" if t.author == bot else "user"
                messages.append({"role": role, "content": t.text})
            examples.append({"messages": messages})
    return examples


EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
WORD_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)
PLACEHOLDER_RE = re.compile(r"<[^<>]{1,30}>")


def style_stats(turns: list[Turn], author: str) -> dict:
    ts = [t for t in turns if t.author == author]
    msgs = [p for t in ts for p in t.parts]
    words = [w.lower() for m in msgs for w in WORD_RE.findall(PLACEHOLDER_RE.sub(" ", m))]
    if not msgs:
        return {}
    return {
        "реплик": len(ts),
        "сообщений": len(msgs),
        "слов": len(words),
        "сообщений_в_реплике_avg": round(len(msgs) / len(ts), 2),
        "слов_в_сообщении_median": statistics.median(len(WORD_RE.findall(m)) for m in msgs),
        "доля_с_маленькой_буквы": round(sum(m[:1].islower() for m in msgs) / len(msgs), 3),
        "доля_с_точкой_в_конце": round(sum(m.rstrip().endswith(".") for m in msgs) / len(msgs), 3),
        "доля_с_эмодзи": round(sum(bool(EMOJI_RE.search(m)) for m in msgs) / len(msgs), 3),
        "доля_стикеров": round(sum(m.startswith("<стикер") for m in msgs) / len(msgs), 3),
        "топ_30_слов": [w for w, _ in Counter(w for w in words if len(w) > 2).most_common(30)],
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", type=Path, help="путь к result.json из Telegram")
    p.add_argument("--out", type=Path, default=Path("data/processed"))
    p.add_argument("--bot", help="имя автора (как в поле from), за которого говорит бот. "
                                 "Не указано — скрипт покажет список авторов и остановится")
    p.add_argument("--system-prompt", default=None,
                   help="системный промпт; по умолчанию генерируется из имён")
    p.add_argument("--session-gap-min", type=float, default=90,
                   help="пауза, после которой начинается новый диалог")
    p.add_argument("--max-turns", type=int, default=12, help="сколько реплик контекста давать модели")
    p.add_argument("--max-chars", type=int, default=2500,
                   help="лимит символов на пример (≈ 800–1200 токенов; бережёт 16 ГБ памяти)")
    p.add_argument("--valid-frac", type=float, default=0.05)
    p.add_argument("--test-frac", type=float, default=0.05)
    p.add_argument("--keep-media", action="store_true",
                   help="оставлять сообщения, состоящие только из медиа (<голосовое>, <фото>...)")
    p.add_argument("--replacements", type=Path,
                   help='JSON вида {"Имя Фамилия": "<имя>"} для анонимизации третьих лиц')
    args = p.parse_args()

    data = json.loads(args.export.read_text(encoding="utf-8"))
    raw = data["messages"] if isinstance(data, dict) else data
    replacements = json.loads(args.replacements.read_text(encoding="utf-8")) if args.replacements else {}

    msgs = [m for m in (parse_message(r, args.keep_media, replacements) for r in raw) if m]
    msgs.sort(key=lambda m: m.ts)
    authors = Counter(m.author for m in msgs)

    print(f"Сообщений после очистки: {len(msgs)} (было {len(raw)})")
    print("Авторы:")
    for a, n in authors.most_common():
        print(f"  {a!r}: {n}")

    if len(authors) > 2:
        print("⚠️  Авторов больше двух — скрипт рассчитан на личную переписку.")
    if not args.bot:
        print("\nЗапустите ещё раз с --bot '<имя из списка выше>'")
        return
    if args.bot not in authors:
        raise SystemExit(f"Автор {args.bot!r} не найден")

    system_prompt = args.system_prompt or (
        "Ты переписываешься в Telegram со своим лучшим другом. "
        "Отвечай в своём обычном стиле."
    )

    sessions = [merge_into_turns(s) for s in split_sessions(msgs, timedelta(minutes=args.session_gap_min))]
    turns = [t for s in sessions for t in s]

    # Делим целыми сессиями по времени, чтобы избежать утечки.
    n = len(sessions)
    n_test = max(1, int(n * args.test_frac))
    n_valid = max(1, int(n * args.valid_frac))
    splits = {
        "train": sessions[: n - n_valid - n_test],
        "valid": sessions[n - n_valid - n_test: n - n_test],
        "test": sessions[n - n_test:],
    }

    args.out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, sess in splits.items():
        ex = build_examples(sess, args.bot, system_prompt, args.max_turns, args.max_chars)
        if name == "train":
            random.Random(42).shuffle(ex)
        write_jsonl(args.out / f"{name}.jsonl", ex)
        counts[name] = len(ex)

    # Символьная модель использует общий отложенный корпус valid + test.
    for name, sess in (("corpus_train.txt", splits["train"]), ("corpus_val.txt", splits["valid"] + splits["test"])):
        with (args.out / name).open("w", encoding="utf-8") as f:
            for s in sess:
                for t in s:
                    f.write(f"{t.author}: {t.text}\n")
                f.write("\n")

    stats = {
        "сессий": n,
        "реплик": len(turns),
        "примеров": counts,
        "период": f"{msgs[0].ts:%Y-%m-%d} — {msgs[-1].ts:%Y-%m-%d}",
        "сплит_по_времени": {k: f"{v[0][0].start:%Y-%m-%d} — {v[-1][-1].end:%Y-%m-%d}" if v else "-"
                             for k, v in splits.items()},
        "средняя_длина_сессии_реплик": round(len(turns) / n, 1),
        "стиль": {a: style_stats(turns, a) for a in authors},
    }
    (args.out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    preview = build_examples(splits["train"][:50], args.bot, system_prompt, args.max_turns, args.max_chars)[:5]
    with (args.out / "preview.txt").open("w", encoding="utf-8") as f:
        for ex in preview:
            for m in ex["messages"][1:]:
                who = "🤖 BOT " if m["role"] == "assistant" else "👤 USER"
                f.write(f"{who}: {m['content']}\n")
            f.write("\n" + "=" * 60 + "\n\n")

    print(f"\nСессий: {n}, реплик: {len(turns)}")
    print(f"Примеров: {counts}")
    print(f"Готово → {args.out}/ (train/valid/test.jsonl, corpus_*.txt, stats.json, preview.txt)")


if __name__ == "__main__":
    main()
