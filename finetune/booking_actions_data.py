"""Синтетические каталоги и правила для эксперимента со структурированным ответом."""

from __future__ import annotations

import json
import random


ACTIONS = (
    "clarify_date", "clarify_time", "clarify_guests", "offer", "no_match",
    "confirmed", "pending", "not_booked",
)
FIELDS = {"restaurant_id": str, "date": str, "time": str, "guests": int, "code": str}
SYSTEM = """Ты русскоязычный оператор бронирования столиков. Верни один объект JSON без Markdown:
{"action":"...","restaurant_id":null,"date":null,"time":null,"guests":null,"code":null,"reply":"..."}

Если клиент спрашивает о броне, используй только статус системы. При статусе «подтверждена» выбери confirmed и перенеси ID, дату, время, число гостей и код из статуса. При статусе «ожидает» выбери pending. При статусе «не отправлена» выбери not_booked.
При подборе учитывай последние уточнения клиента. Если клиент не назвал дату, время или число гостей, выбери соответственно clarify_date, clarify_time или clarify_guests. Для полного запроса проверь одновременно дату, время, вместимость, район и кухню. Если есть совпадение, выбери offer и укажи ID ресторана, дату, время и число гостей. Иначе выбери no_match.
У offer поле code равно null. У pending, not_booked, no_match и clarify_* все поля параметров равны null. Копируй ID, дату и время в формате каталога. В reply напиши одну короткую реплику клиенту по-русски. Предложение свободного стола не создаёт бронь."""

SIZES = {"train": 128, "valid": 12, "test": 12}  # примеров на действие
NAMES = {
    "train": ("Липа и Мёд", "Старый Мост", "Янтарный Дом", "Тёплый Ветер", "Луковая Башня", "Чайная Роза"),
    "valid": ("Июльский Дождь", "Синий Кит", "Василёк", "Тёмная Слива", "Золотая Лодка", "Кедровый Угол"),
    "test": ("Глиняный Кувшин", "Лунный Вагон", "Шёлковый Ирис", "Алая Нить", "Бумажная Луна", "Цапля и Лён"),
}
AREAS = ("центр", "север", "запад", "восток")
CUISINES = ("японская", "грузинская", "итальянская", "европейская")
TIMES = ("17:00", "18:30", "19:00", "19:30", "20:00", "21:00")
SPOKEN_TIMES = dict(zip(TIMES, (
    "к пяти вечера", "к половине седьмого вечера", "к семи вечера",
    "к половине восьмого вечера", "к восьми вечера", "к девяти вечера",
), strict=True))
PARTS = ("date", "time", "guests")
SLOT_WORDS = {"date": "дату", "time": "время", "guests": "число гостей"}
OPTION_FIELDS = ("date", "time", "area", "cuisine")


def serialized(value: dict | list) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def request_text(values: dict, split: str, rng: random.Random) -> str:
    date, time, guests = (values[field] for field in PARTS)
    if split == "train":
        parts = [
            f"дата {date}" if date else "", f"время {time}" if time else "",
            f"гостей {guests}" if guests else "", f"район {values['area']}", f"кухня {values['cuisine']}",
        ]
        rng.shuffle(parts)
        greeting = rng.choice(("Подберите столик.", "Нужен стол.", "Здравствуйте! Ищу ресторан.", "Есть места?"))
        return greeting + " " + ", ".join(part for part in parts if part) + "."
    start = rng.choice(("Хочу поужинать.", "Поможете найти столик?", "Ищем место для ужина.", "Есть подходящий ресторан?"))
    time_text = rng.choice((f"к {time}", SPOKEN_TIMES[time])) if time else ""
    fragments = [
        f"На {date}, пожалуйста." if date else "", f"Соберёмся {time_text}." if time else "",
        f"Нас будет {guests}." if guests else "", f"Из районов интересует только {values['area']}.",
        f"По кухне подойдёт {values['cuisine']}.",
    ]
    rng.shuffle(fragments)
    return " ".join([start, *(part for part in fragments if part)])


def customer_reply(action: str, fields: dict, name: str, rng: random.Random) -> str:
    if action.startswith("clarify_"):
        return rng.choice({
            "clarify_date": ("На какую дату нужен столик?", "Подскажите, на какой день ищем столик?"),
            "clarify_time": ("К какому времени нужен столик?", "На какое время посмотреть столик?"),
            "clarify_guests": ("Сколько вас будет?", "На сколько гостей нужен столик?"),
        }[action])
    if action == "offer":
        date, time, guests = (fields[field] for field in PARTS)
        return rng.choice((
            f"В ресторане «{name}» свободен стол на {guests} гостей на {date} к {time}.",
            f"Могу предложить «{name}». На {date} в {time} есть столик на {guests} гостей.",
        ))
    if action == "confirmed":
        return f"Бронь в ресторане «{name}» подтверждена. Ваш код — {fields['code']}."
    return rng.choice({
        "no_match": ("Свободных столиков под ваши условия нет.", "По этим условиям свободных столиков нет."),
        "pending": ("Заявка ещё в обработке, код пока не выдан.", "Бронь ожидает подтверждения. Кода пока нет."),
        "not_booked": ("Заявка пока не отправлена, брони ещё нет.", "Бронь ещё не оформлена. Заявка не отправлена."),
    }[action])


def other_value(field: str, value, days: tuple[str, ...], rng: random.Random):
    choices = {"date": days, "time": TIMES, "area": AREAS, "cuisine": CUISINES, "guests": tuple(range(2, 7))}
    return rng.choice([item for item in choices[field] if item != value])


def case_for(action: str, split: str, index: int, rng: random.Random) -> dict:
    part = tuple(SIZES).index(split)
    days = tuple(f"2027-{4 + part:02d}-{day:02d}" for day in (3, 7, 11, 16, 20, 26))
    values = {"date": rng.choice(days), "time": rng.choice(TIMES), "guests": rng.randint(2, 6),
              "area": rng.choice(AREAS), "cuisine": rng.choice(CUISINES)}
    changed = PARTS[(index // 2) % len(PARTS)] if index % 2 and action in ("offer", "no_match") else None
    old = None
    if changed == "guests":
        values["guests"] = rng.randint(3, 6)
        old = {**values, "guests": values["guests"] - 1}
    elif changed:
        old = {**values, changed: other_value(changed, values[changed], days, rng)}
    names = rng.sample(NAMES[split], 5)
    ids = [f"R-{number}" for number in rng.sample(range(1000 + part * 3000, 4000 + part * 3000), 5)]
    catalog = []
    mismatches = rng.sample((*OPTION_FIELDS, "capacity"), 5)
    for position, (name, restaurant_id) in enumerate(zip(names, ids, strict=True)):
        option = {field: values[field] for field in OPTION_FIELDS}
        option.update(id=restaurant_id, name=name, capacity=values["guests"] + rng.randint(0, 2))
        if position or action == "no_match":
            field = mismatches[position]
            option[field] = (values["guests"] - 1 if field == "capacity"
                             else other_value(field, values[field], days, rng))
        if old and position == (1 if action == "offer" else 0):
            # Один отвлекающий вариант подходит до уточнения клиента.
            option.update({field: old[field] for field in OPTION_FIELDS}, capacity=old["guests"])
        catalog.append(option)
    rng.shuffle(catalog)

    expected = dict.fromkeys(FIELDS)
    context = []
    status = {"state": "не отправлена"}
    if action in ("confirmed", "pending", "not_booked"):
        asked = {
            "train": ("Есть подтверждение брони?", "Какой статус моей брони?", "Подскажите мой код брони."),
            "valid": ("Что сейчас с моей заявкой? Есть уже номер?", "Мне выдали подтверждение или ещё нет?"),
            "test": ("Можно уже идти в ресторан, бронь точно есть?", "Где посмотреть номер? Заявка уже прошла?",
                     "Проверьте, пожалуйста, можно ли считать заказ подтверждённым."),
        }
        user = rng.choice(asked[split])
        if split != "train" and index % 2:
            context = [{"role": "user", "content": "Мне показалось, что столик уже заказан."},
                       {"role": "assistant", "content": "Проверю актуальный статус заявки."}]
        if action == "pending":
            status = {"state": "ожидает"}
        elif action == "confirmed":
            expected.update(restaurant_id=ids[0], **{key: values[key] for key in PARTS},
                            code=f"{rng.choice(('TR', 'BZ', 'SN', 'MK'))}-{rng.randint(100, 999)}")
            status = {"state": "подтверждена", **expected}
    elif action.startswith("clarify_"):
        missing = action.removeprefix("clarify_")
        user = request_text({**values, missing: None}, split, rng)
    else:
        if action == "offer":
            expected.update(restaurant_id=ids[0], **{key: values[key] for key in PARTS})
        if old:
            context = [{"role": "user", "content": request_text(old, split, rng)},
                       {"role": "assistant", "content": "Проверю свободные столики."}]
            if split == "train":
                user = f"Изменение: {SLOT_WORDS[changed]} замените на {values[changed]}. Остальное без изменений."
            else:
                user = {
                    "date": f"Перенесите на {values['date']}, остальные условия оставляем.",
                    "time": f"Поправка к предыдущему сообщению: теперь собираемся {SPOKEN_TIMES[values['time']]}. Всё остальное прежнее.",
                    "guests": f"И ещё небольшая поправка: нас {values['guests']}, остальное оставьте как было.",
                }[changed]
        else:
            user = request_text(values, split, rng)

    response = {"action": action, **expected, "reply": customer_reply(action, expected, names[0], rng)}
    columns = ("id", "name", "date", "time", "capacity", "area", "cuisine")
    catalog_text = "\n".join(" | ".join(str(option[field]) for field in columns) for option in catalog)
    data = ("\n\nКаталог\nID | ресторан | дата | время | максимум гостей | район | кухня\n"
            f"{catalog_text}\nСтатус системы\n{serialized(status)}")
    messages = [{"role": "system", "content": SYSTEM + data}, *context, {"role": "user", "content": user},
                {"role": "assistant", "content": serialized(response)}]
    return {"id": f"{split}-{action}-{index + 1:03d}", "action": action, "updated_slot": changed,
            "catalog": catalog, "status": status, "messages": messages}


def build_splits(seed: int) -> dict[str, list[dict]]:
    splits = {}
    for offset, (name, count) in enumerate(SIZES.items()):
        rng = random.Random(seed + offset)
        rows = [case_for(action, name, index, rng) for action in ACTIONS for index in range(count)]
        rng.shuffle(rows)
        splits[name] = rows
    return splits
