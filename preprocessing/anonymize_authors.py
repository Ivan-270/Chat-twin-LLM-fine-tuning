"""
Заменяет имена авторов в result.json на "me" и "friend" (файл перезаписывается).

    python3 -m preprocessing.anonymize_authors data/raw/result.json

Скрипт покажет список авторов и спросит, кто из них вы.
С флагом --names-in-text имена и фамилии авторов заменяются на <имя> и в тексте сообщений.
Уменьшительные формы ("Ванёк", "Петюня") так не ловятся — их добавьте в replacements.json
для preprocessing.prepare_data.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path, help="result.json")
    p.add_argument("--names-in-text", action="store_true",
                   help="также заменить имена/фамилии авторов в тексте сообщений на <имя>")
    args = p.parse_args()

    data = json.loads(args.path.read_text(encoding="utf-8"))
    msgs = data["messages"]
    authors = Counter(m.get("from") for m in msgs if m.get("type") == "message" and m.get("from"))

    if set(authors) <= {"me", "friend"}:
        print("Имена уже заменены.")
        return
    if len(authors) != 2:
        raise SystemExit(f"Ожидалось 2 автора, найдено {len(authors)}: {list(authors)}")

    names = list(authors)
    for i, a in enumerate(names, 1):
        print(f"  {i}. {a} ({authors[a]} сообщений)")
    choice = input("Кто из них вы? Введите 1 или 2: ").strip()
    if choice not in ("1", "2"):
        raise SystemExit("Нужно ввести 1 или 2")
    me = names[int(choice) - 1]
    mapping = {me: "me", next(a for a in names if a != me): "friend"}

    name_re = None
    if args.names_in_text:
        parts = {w for n in names for w in n.split() if len(w) >= 3}
        name_re = re.compile(r"\b(" + "|".join(map(re.escape, sorted(parts, key=len, reverse=True))) + r")\b",
                             re.IGNORECASE)

    def clean(text):
        if name_re is None:
            return text
        if isinstance(text, str):
            return name_re.sub("<имя>", text)
        return [clean(t) if isinstance(t, str) else {**t, "text": clean(t.get("text", ""))} for t in text]

    replaced_in_text = 0
    for m in msgs:
        if m.get("from") in mapping:
            m["from"] = mapping[m["from"]]
        if m.get("forwarded_from") in mapping:
            m["forwarded_from"] = mapping[m["forwarded_from"]]
        m.pop("from_id", None)
        if name_re is not None and "text" in m:
            new = clean(m["text"])
            replaced_in_text += new != m["text"]
            m["text"] = new

    # Метаданные чата из JSON-экспорта тоже содержат имя собеседника
    if isinstance(data, dict):
        for key in ("name", "id"):
            data.pop(key, None)

    args.path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(f"Готово: {mapping[me]!r} ← вы, 'friend' ← собеседник. Файл перезаписан: {args.path}")
    if name_re is not None:
        print(f"Сообщений с заменёнными именами в тексте: {replaced_in_text}")


if __name__ == "__main__":
    main()
