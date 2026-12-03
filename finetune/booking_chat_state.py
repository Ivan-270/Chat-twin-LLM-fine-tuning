"""Сбор условий и проверка решений в интерактивном симуляторе."""

from __future__ import annotations

import random
import re
from datetime import date

from booking_actions_data import AREAS, CUISINES, FIELDS, OPTION_FIELDS, PARTS, SPOKEN_TIMES, customer_reply


MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
DATE = re.compile(
    rf"\b(?:(?P<iso>\d{{4}}-\d{{2}}-\d{{2}})|"
    rf"(?P<day>\d{{1,2}})\s+(?P<month>{'|'.join(MONTHS)})\s+(?P<year>\d{{4}}))\b"
)
SPOKEN_CLOCKS = {phrase: clock for clock, phrase in SPOKEN_TIMES.items()}
TIME = re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d\b|" + "|".join(map(re.escape, SPOKEN_CLOCKS)))
AREA = re.compile(rf"\b({'|'.join(AREAS)})\w*\b")
CUISINE = re.compile(rf"\b({'|'.join(kind.removesuffix('ая') for kind in CUISINES)})\w*\b")
NUMBER_WORDS = {
    word: number
    for number, forms in enumerate((
        "один одна одного одну", "два две двое двоих двух", "три трое троих трех",
        "четыре четверо четверых четырех", "пять пятеро пятерых пяти",
        "шесть шестеро шестерых шести", "семь семеро семерых семи",
        "восемь восемьмя восьмеро восьмерых восьми", "девять девятеро девятерых девяти", "десять десяти",
    ), 1)
    for word in forms.split()
}
COUNT = rf"(?:[1-9]\d?|{'|'.join(NUMBER_WORDS)})"
PARTY = re.compile(
    rf"\b(?:(?:нас(?:\s+будет)?\s+|гостей\s*[:—]?\s*)({COUNT})|"
    rf"({COUNT})\s+(?:гост\w*|человек\w*|персон\w*))\b"
)
SHORT_PARTY = re.compile(rf"(?:на\s+|будет\s+)?({COUNT})[.!?]?")
STATUS_QUESTION = re.compile(r"\b(?:статус|подтвержд\w*|код\s+брони|номер\s+брони)\b|"
                             r"\b(?:код|номер|прошл[аио])\b.*\bзаявк\w*\b")
STATUS_ACTIONS = {"подтверждена": "confirmed", "ожидает": "pending", "не отправлена": "not_booked"}
LABELS = {"date": "Дата", "time": "Время", "guests": "Гостей", "area": "Район", "cuisine": "Кухня"}


def update_request(state: dict, message: str) -> None:
    text = message.casefold().replace("ё", "е").strip()
    for match in DATE.finditer(text):
        try:
            day = (date.fromisoformat(match["iso"]) if match["iso"]
                   else date(int(match["year"]), MONTHS.index(match["month"]) + 1, int(match["day"])))
        except ValueError:
            continue
        state["date"] = day.isoformat()
    for match in TIME.finditer(text):
        value = match[0]
        state["time"] = SPOKEN_CLOCKS.get(value, value.zfill(5))
    for match in AREA.finditer(text):
        state["area"] = match[1]
    for match in CUISINE.finditer(text):
        state["cuisine"] = match[1] + "ая"
    word = ""
    for match in PARTY.finditer(text):
        word = match[1] or match[2]
    if short := SHORT_PARTY.fullmatch(text):
        word = short[1]
    if word:
        state["guests"] = int(word) if word.isdecimal() else NUMBER_WORDS[word]


def checked_decision(scenario: dict, state: dict, message: str) -> dict:
    fields = dict.fromkeys(FIELDS)
    name = ""
    if STATUS_QUESTION.search(message.casefold().replace("ё", "е")):
        status = scenario["status"]
        action = STATUS_ACTIONS[status["state"]]
        if action == "confirmed":
            fields.update({key: status[key] for key in FIELDS})
            name = next(item["name"] for item in scenario["catalog"] if item["id"] == fields["restaurant_id"])
    elif missing := next((part for part in PARTS if part not in state), None):
        action = f"clarify_{missing}"
    else:
        option = next((
            item for item in scenario["catalog"]
            if item["capacity"] >= state["guests"]
            and all(item[key] == state[key] for key in OPTION_FIELDS if key in state)
        ), None)
        action = "offer" if option else "no_match"
        if option:
            fields.update(restaurant_id=option["id"], **{key: state[key] for key in PARTS})
            name = option["name"]
    return {"action": action, **fields, "reply": customer_reply(action, fields, name, random.Random(42))}


def request_summary(state: dict) -> str:
    return ", ".join(f"{label.lower()} {state[key]}" for key, label in LABELS.items() if key in state)
