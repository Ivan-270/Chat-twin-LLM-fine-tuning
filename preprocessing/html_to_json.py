"""
Склеивает HTML-экспорт Telegram (messages.html, messages2.html, ...) в один result.json
в том же формате, что и JSON-экспорт Telegram, для preprocessing.prepare_data.

Запуск (uv сам поставит Python 3.12 и beautifulsoup4 во временное окружение):
    uv run --python 3.12 --with beautifulsoup4 python -m preprocessing.html_to_json <папка_с_html> -o data/raw/result.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bs4 import BeautifulSoup, Tag

# Старые экспорты могут опускать UTC-смещение.
DATE_RE = re.compile(r"(\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2})(?:\s*UTC([+-]\d{2}):?(\d{2}))?")
EMOJI_RE = re.compile("[\U0001F300-\U0001FAFF☀-➿]+")
TG_ID_RE = re.compile(r"^message(\d+)$")
REPLY_RE = re.compile(r"(?:go_to_message|GoToMessage\()(\d+)")

# Классы media_* одинаковы для всех языков экспорта.
MEDIA_CLASS_MAP = {
    "media_voice_message": ("media_type", "voice_message"),
    "media_audio_file": ("media_type", "audio_file"),
    "media_video": ("media_type", "video_file"),
    "media_photo": ("photo", "(not included)"),
    "media_file": ("file", "(not included)"),
    "media_location": ("location_information", {}),
    "media_live_location": ("location_information", {}),
    "media_venue": ("location_information", {}),
    "media_contact": ("contact_information", {}),
    "media_poll": ("poll", {}),
}
MEDIA_TITLE_MAP = [
    (("sticker", "стикер"), ("media_type", "sticker")),
    (("voice", "голосов"), ("media_type", "voice_message")),
    (("video message", "видеосообщ"), ("media_type", "video_message")),
    (("animation", "gif", "анимац"), ("media_type", "animation")),
    (("video", "видео"), ("media_type", "video_file")),
    (("audio", "аудио"), ("media_type", "audio_file")),
    (("photo", "фото"), ("photo", "(not included)")),
    (("poll", "опрос"), ("poll", {})),
    (("location", "геопозиц", "местополож"), ("location_information", {})),
    (("contact", "контакт"), ("contact_information", {})),
]


def natural_key(p: Path) -> int:
    m = re.search(r"(\d+)", p.stem)
    return int(m.group(1)) if m else 1  # messages.html идёт первым.


def child(tag: Tag, cls: str) -> Tag | None:
    """Прямой потомок с классом — чтобы не зацепить from_name/text внутри пересланного."""
    return tag.find(lambda t: isinstance(t, Tag) and cls in (t.get("class") or []), recursive=False)


def extract_text(div: Tag | None) -> str:
    if div is None:
        return ""
    for br in div.find_all("br"):
        br.replace_with("\n")
    return div.get_text().strip()


FALLBACK_FORMATS = [
    "%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y, %H:%M:%S", "%d.%m.%Y, %H:%M",
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M",
    "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y, %I:%M:%S %p", "%m/%d/%Y, %I:%M %p",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
]
TZ_RE = re.compile(r"\s*(?:UTC|GMT)\s*([+-])(\d{1,2}):?(\d{2})?")


# "18 марта 2023, 09:09:52" / "18 March 2023, 09:09:52"
WORD_DATE_RE = re.compile(r"(\d{1,2})\s+([^\W\d_]+)\.?\s+(\d{4}),?\s+(\d{1,2}):(\d{2})(?::(\d{2}))?\s*([AaPp][Mm])?")
MONTHS = {
    "янв": 1, "фев": 2, "мар": 3, "апр": 4, "мая": 5, "май": 5, "июн": 6,
    "июл": 7, "авг": 8, "сен": 9, "окт": 10, "ноя": 11, "дек": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def parse_word_date(s: str) -> datetime | None:
    m = WORD_DATE_RE.search(s)
    if not m:
        return None
    month = MONTHS.get(m.group(2).lower()[:3])
    if month is None:
        return None
    hour = int(m.group(4))
    if m.group(7):
        hour = hour % 12 + (12 if m.group(7).lower() == "pm" else 0)
    return datetime(int(m.group(3)), month, int(m.group(1)), hour, int(m.group(5)), int(m.group(6) or 0))


def parse_date_string(s: str) -> datetime | None:
    s = s.strip()
    tz = None
    tzm = TZ_RE.search(s)
    if tzm:
        sign = -1 if tzm.group(1) == "-" else 1
        tz = timezone(sign * timedelta(hours=int(tzm.group(2)), minutes=int(tzm.group(3) or 0)))
        s = TZ_RE.sub("", s).strip()
    if dt := parse_word_date(s):
        return dt.replace(tzinfo=tz) if tz else dt
    for fmt in FALLBACK_FORMATS:
        try:
            dt = datetime.strptime(s, fmt)
            return dt.replace(tzinfo=tz) if tz else dt
        except ValueError:
            continue
    return None


def parse_date(msg: Tag, body: Tag) -> datetime | None:
    candidates = []
    d = child(body, "date")
    if d is not None:
        candidates.append(d)
    candidates += [t for t in msg.find_all(class_=re.compile("date"))
                   if not t.find_parent(class_="forwarded")]
    for t in candidates:
        for val in (t.get("title"), t.get("datetime"), t.get_text(" ", strip=True)):
            if val and (dt := parse_date_string(val)):
                return dt
    for t in msg.find_all(True):
        for attr, val in t.attrs.items():
            if isinstance(val, str) and re.search(r"\d{2,4}[./-]\d{2}[./-]\d{2,4}", val):
                if dt := parse_date_string(val):
                    return dt
    return None


def skeleton(tag: Tag, depth: int = 0, out: list[str] | None = None) -> list[str]:
    """Структура HTML без содержимого: буквы → •, цифры (даты) остаются."""
    out = [] if out is None else out
    mask = lambda s: re.sub(r"[^\W\d_]", "•", s)
    attrs = " ".join(f'{k}="{mask(" ".join(v) if isinstance(v, list) and k != "class" else (" ".join(v) if isinstance(v, list) else v))}"'
                     if k != "class" else f'class="{" ".join(v)}"'
                     for k, v in tag.attrs.items() if k not in ("href", "src", "style"))
    out.append("  " * depth + f"<{tag.name} {attrs}>".replace(" >", ">"))
    for c in tag.children:
        if isinstance(c, Tag):
            skeleton(c, depth + 1, out)
        elif str(c).strip():
            out.append("  " * (depth + 1) + repr(mask(str(c).strip())[:60]))
    return out


def detect_media(body: Tag, unknown: Counter) -> dict:
    wrap = child(body, "media_wrap")
    if wrap is None:
        return {}
    if wrap.select_one(".sticker_wrap, img.sticker"):
        return {"media_type": "sticker"}
    if wrap.select_one(".animated_wrap"):
        return {"media_type": "animation"}
    if wrap.select_one(".photo_wrap"):
        return {"photo": "(not included)"}
    if wrap.select_one(".video_file_wrap"):
        return {"media_type": "video_file"}

    media = wrap.select_one(".media")
    if media is None:
        unknown["media_wrap без .media"] += 1
        return {}
    classes = media.get("class") or []
    title_el = media.select_one(".title")
    title = title_el.get_text(strip=True).lower() if title_el else ""
    status_el = media.select_one(".status")
    status = status_el.get_text(strip=True) if status_el else ""

    result = None
    for keys, res in MEDIA_TITLE_MAP:  # Подпись уточняет тип медиа.
        if any(k in title for k in keys):
            result = res
            break
    if result is None:
        for c in classes:
            if c in MEDIA_CLASS_MAP:
                result = MEDIA_CLASS_MAP[c]
                break
    if result is None:
        unknown[f"{' '.join(classes)} | {title}"] += 1
        return {}

    out = {result[0]: result[1]}
    if result == ("media_type", "sticker"):
        emoji = EMOJI_RE.search(status)
        if emoji:
            out["sticker_emoji"] = emoji.group(0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export_dir", type=Path, help="папка, где лежат messages*.html")
    p.add_argument("-o", "--out", type=Path, default=Path("data/raw/result.json"))
    p.add_argument("--inspect", action="store_true",
                   help="показать структуру первых сообщений (буквы скрыты) и выйти")
    args = p.parse_args()

    files = sorted(args.export_dir.glob("messages*.html"), key=natural_key)
    if not files:
        raise SystemExit(f"В {args.export_dir} нет файлов messages*.html")

    if args.inspect:
        soup = BeautifulSoup(files[0].read_text(encoding="utf-8"), "html.parser")
        msgs = [m for m in soup.select("div.message") if "service" not in (m.get("class") or [])][:3]
        if not msgs:
            print("div.message не найдено. Начало <body>:")
            msgs = [soup.body] if soup.body else []
        for m in msgs:
            print("\n".join(skeleton(m)[:40]))
            print("-" * 40)
        return
    print(f"Файлов: {len(files)} ({files[0].name} … {files[-1].name})")

    messages: list[dict] = []
    unknown: Counter = Counter()
    empty = 0
    no_date = 0
    last_author = None

    for f in files:
        soup = BeautifulSoup(f.read_text(encoding="utf-8"), "html.parser")
        for msg in soup.select("div.message"):
            classes = msg.get("class") or []
            if "service" in classes:
                messages.append({"id": len(messages), "type": "service"})
                continue
            body = child(msg, "body")
            if body is None:
                continue

            # Блоки joined наследуют автора предыдущего сообщения.
            name_el = child(body, "from_name")
            if name_el is not None:
                last_author = name_el.get_text(strip=True)

            dt = parse_date(msg, body)
            if dt is None:
                no_date += 1
                continue

            id_m = TG_ID_RE.search(msg.get("id", ""))
            m: dict = {
                "id": int(id_m.group(1)) if id_m else -len(messages) - 1,
                "type": "message",
                "date": dt.replace(tzinfo=None).isoformat(),
                "date_unixtime": str(int(dt.timestamp())),
                "from": last_author,
                "text": extract_text(child(body, "text")),
            }
            reply = child(body, "reply_to")
            if reply is not None:
                link = reply.find("a")
                ref = REPLY_RE.search((link.get("href", "") + " " + link.get("onclick", "")) if link else "")
                if ref:
                    m["reply_to_message_id"] = int(ref.group(1))
            fwd = child(body, "forwarded")
            if fwd is not None:
                fwd_name = child(fwd, "from_name")
                m["forwarded_from"] = fwd_name.get_text(" ", strip=True) if fwd_name else "unknown"
            media = detect_media(body, unknown)
            m.update(media)

            if not m["text"] and not media and "forwarded_from" not in m:
                empty += 1
            messages.append(m)

    real = [m for m in messages if m["type"] == "message"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"messages": messages}, ensure_ascii=False), encoding="utf-8")

    print(f"Сообщений: {len(real)}, служебных: {len(messages) - len(real)}")
    if real:
        print(f"Период: {real[0]['date'][:10]} — {real[-1]['date'][:10]}")
    print("Авторы:", dict(Counter(m["from"] for m in real)))
    print("Медиа:", dict(Counter(m.get("media_type") or next((k for k in ("photo", "file", "poll",
          "location_information", "contact_information") if k in m), "—") for m in real if len(m) > 6)))
    print(f"Пересланных: {sum('forwarded_from' in m for m in real)}")
    ids = {m["id"] for m in real}
    replies = [m for m in real if "reply_to_message_id" in m]
    resolved = sum(m["reply_to_message_id"] in ids for m in replies)
    print(f"Явных ответов (Reply): {len(replies)} ({len(replies) / max(1, len(real)):.1%} сообщений), "
          f"из них ссылаются на найденное сообщение: {resolved}")
    for a in sorted({m["from"] for m in real}, key=str):
        own = [m for m in real if m["from"] == a]
        print(f"  {a}: {sum('reply_to_message_id' in m for m in own) / max(1, len(own)):.1%} сообщений — ответы")
    if empty:
        print(f"⚠️  Пустых сообщений (ни текста, ни распознанного медиа): {empty}")
    if no_date:
        print(f"⚠️  Сообщений без даты (пропущены): {no_date}")
    if unknown:
        print("⚠️  Нераспознанные медиа (класс | заголовок):")
        for k, v in unknown.most_common(10):
            print(f"     {v:>5}  {k}")
    print(f"Готово → {args.out}")


if __name__ == "__main__":
    main()
