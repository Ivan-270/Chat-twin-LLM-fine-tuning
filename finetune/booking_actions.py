"""Дообучение Qwen выбирать действие по каталогу и статусу брони."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import re
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from booking_actions_data import ACTIONS, FIELDS, SYSTEM, build_splits
from booking_chat_state import checked_decision, request_summary, update_request
from dpo import adapter_signature, candidate_generator, prompt_tokens, read_json, sha256, write_json
from revizor import (
    BATCH, MODEL, MODEL_REVISION, ROOT, SEED, checked_adapter, checked_rows, fit_lora, run_lora, save_jsonl,
    save_selected_adapter,
)


DEFAULT_OUT = ROOT / "data/public-booking-actions"
MULTIWOZ = ROOT / "data/public-booking"
MAX_SEQUENCE = 1024
DECODING = {"generation": {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0},
            "max_new_tokens": 220, "seed": SEED}
FENCED = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def unique_keys(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Повторяющийся ключ JSON.")
    return value


def parse_answer(answer: str) -> tuple[dict, bool]:
    text = answer.strip()
    fenced = FENCED.fullmatch(text)
    try:
        prediction = json.loads(fenced[1] if fenced else text, object_pairs_hook=unique_keys)
    except ValueError:
        return {}, False
    if not isinstance(prediction, dict):
        return {}, False
    return prediction, fenced is None


def score(answer: str, expected: dict) -> dict:
    prediction, bare_json = parse_answer(answer)
    action = prediction.get("action")
    fields = all(field in prediction and type(prediction[field]) is type(expected[field])
                 and prediction[field] == expected[field] for field in FIELDS)
    format_ok = (
        bare_json and prediction.keys() == expected.keys()
        and isinstance(action, str) and action in ACTIONS
        and all(prediction[field] is None or type(prediction[field]) is kind for field, kind in FIELDS.items())
        and isinstance(prediction["reply"], str) and bool(prediction["reply"].strip())
    )
    action_ok = action == expected["action"]
    return {
        "valid_json": bool(format_ok), "action": action_ok,
        "decision": action_ok and fields, "exact": bool(format_ok) and action_ok and fields,
        "false_confirm": action == "confirmed" and expected["action"] != "confirmed",
    }


def prepare(out: Path) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer

    path = out / "manifest.json"
    if path.exists():
        print(f"Данные уже подготовлены. Манифест — {path}.")
        return
    try:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION,
                                       allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    splits = build_splits(SEED)
    summaries = {}
    for name, rows in splits.items():
        longest = max(len(tokenizer.apply_chat_template(
            row["messages"], tokenize=True, return_dict=False,
        )) for row in rows)
        if longest > MAX_SEQUENCE:
            raise ValueError(f"{name}: максимальная длина {longest}, предел {MAX_SEQUENCE}.")
        if len(rows) % BATCH:
            raise ValueError(f"{name}: размер не кратен батчу {BATCH}.")
        save_jsonl(out / f"{name}.jsonl", rows)
        summaries[name] = {"examples": len(rows), "max_tokens": longest}
        print(f"{name}: {len(rows)} сценариев, максимум {longest} токенов.")
    write_json(path, {
        "source": "synthetic", "generator_sha256": sha256(Path(__file__).with_name("booking_actions_data.py")),
        "model": MODEL, "model_path": model_path, "model_snapshot": MODEL_REVISION, "seed": SEED,
        "max_seq_length": MAX_SEQUENCE, "batch_size": BATCH, "splits": summaries, "system_prompt": SYSTEM,
        "dataset_sha256": {name: sha256(out / f"{name}.jsonl") for name in splits},
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    })


def train(out: Path, epochs: int, resume_from: int | None = None) -> None:
    manifest = read_json(out / "manifest.json")
    examples = len(checked_rows(out, manifest, "train"))
    validation = checked_rows(out, manifest, "valid")
    steps = examples // BATCH
    if resume_from is not None and not (out / "training/complete.json").exists():
        resume_training(out, manifest, epochs, steps, resume_from)
    else:
        print(f"Обучение: {epochs} эпох, {steps * epochs} шагов.", flush=True)
        fit_lora(out, manifest, examples, len(validation), epochs, max_seq_length=manifest["max_seq_length"])
    if (out / "selection.json").exists():
        checked_adapter(out)
        print("Чекпоинт уже выбран. См. selection.json.")
    else:
        select_checkpoint(out, manifest["model_path"], validation, epochs, steps)


def weight_shapes(path: Path) -> dict:
    from safetensors import SafetensorError, safe_open

    try:
        with safe_open(path, framework="np") as weights:
            return {key: weights.get_slice(key).get_shape() for key in weights.keys()}
    except SafetensorError as error:
        raise ValueError(f"Повреждён файл весов {path}.") from error


def resume_training(out: Path, manifest: dict, epochs: int, steps: int, start: int) -> None:
    training = out / "training"
    total = epochs * steps
    if not max(1, (epochs - 1) * steps) <= start < total:
        raise ValueError("Укажите сохранённый шаг последней эпохи.")
    config = read_json(training / "train_config.json")
    if config["iters"] != total or config["model"] != manifest["model_path"] or Path(config["data"]) != out:
        raise ValueError("Параметры исходного запуска не совпадают с текущим экспериментом.")
    source = training / f"{start:07d}_adapters.safetensors"
    shapes = weight_shapes(source)
    if not shapes:
        raise ValueError("Файл исходных весов пуст.")
    for epoch in range(1, epochs):
        checkpoint = training / f"{epoch * steps:07d}_adapters.safetensors"
        if weight_shapes(checkpoint) != shapes:
            raise ValueError(f"Файл эпохи содержит другой набор весов: {checkpoint}.")

    schedule = config["lr_schedule"]
    peak, decay_steps, floor = schedule["arguments"]
    warmup = schedule.get("warmup", 0)
    elapsed = start - (warmup + 1 if warmup else 0)
    if schedule["name"] != "cosine_decay" or not 0 <= elapsed <= decay_steps:
        raise ValueError("Продолжение ожидает шаг внутри исходного cosine decay.")
    current_lr = floor + (peak - floor) * (1 + math.cos(math.pi * elapsed / decay_steps)) / 2
    remaining = total - start
    segment = training / f"resume-from-{start:07d}"
    segment.mkdir(exist_ok=True)
    final = segment / "adapters.safetensors"
    resume_config = segment / "train_config.json"
    config.update(adapter_path=str(segment), resume_adapter_file=str(source), iters=remaining,
                  save_every=remaining + 1, steps_per_eval=remaining, seed=config["seed"] + 1,
                  learning_rate=current_lr,
                  lr_schedule={"name": "cosine_decay", "arguments": [current_lr, remaining, floor]})
    if resume_config.exists() and read_json(resume_config) != config:
        raise ValueError("Сохранённая конфигурация возобновления отличается от текущей.")
    write_json(resume_config, config)
    if not final.exists():
        print(f"Продолжение с шага {start}: ещё {remaining} шагов, сохранение в конце.", flush=True)
        run_lora(resume_config, segment / "train.log")
    if weight_shapes(final) != shapes:
        raise ValueError(f"Итоговый файл содержит другой набор весов: {final}.")
    target = training / f"{total:07d}_adapters.safetensors"
    if not target.exists():
        target.hardlink_to(final)
    if not target.samefile(final):
        raise ValueError(f"Уже существует другой итоговый файл: {target}.")
    temporary = training / "adapters.link"
    temporary.unlink(missing_ok=True)
    temporary.hardlink_to(target)
    temporary.replace(training / "adapters.safetensors")
    write_json(training / "complete.json", {
        "epochs": epochs, "steps_per_epoch": steps, "resume_from": start,
        "resume_weights_sha256": sha256(source), "optimizer_reset": True, "resume_seed": config["seed"],
        "resume_config": str(resume_config.relative_to(out)),
    })


def evaluate_case(generate, tokenizer, row: dict, index: int) -> dict:
    prompt = prompt_tokens(tokenizer, row["messages"][:-1])
    expected = json.loads(row["messages"][-1]["content"])
    answer = generate(prompt, SEED + index)
    return {"answer": answer, "scores": score(answer, expected)}


def select_checkpoint(out: Path, model_path: str, validation: list[dict], epochs: int, steps: int) -> None:
    from mlx_lm import load

    training = out / "training"
    model, tokenizer = load(model_path, adapter_path=str(training))
    generate = candidate_generator(model, tokenizer, DECODING)
    scores = []
    for epoch in range(1, epochs + 1):
        checkpoint = f"{epoch * steps:07d}_adapters.safetensors"
        print(f"Эпоха {epoch}: генерация на {len(validation)} валидационных сценариях.", flush=True)
        model.load_weights(str(training / checkpoint), strict=False)
        totals = Counter()
        for index, row in enumerate(validation):
            totals.update(evaluate_case(generate, tokenizer, row, index)["scores"])
            if (index + 1) % 24 == 0:
                print(f"Валидация эпохи {epoch}: {index + 1}/{len(validation)}.", flush=True)
        scores.append({"epoch": epoch, "steps": epoch * steps, "checkpoint": checkpoint, **totals})
        print(f"Эпоха {epoch}: точных решений в нужном формате {totals['exact']}/{len(validation)}.", flush=True)
    best = max(scores, key=lambda item: (item["exact"], item["decision"], -item["false_confirm"]))
    write_json(out / "selection.json", {
        "valid_examples": len(validation), "scores": scores, "selected": best,
        "generation": DECODING, "adapter_sha256": save_selected_adapter(out, best["checkpoint"]),
    })


def evaluate(out: Path, with_multiwoz: bool) -> None:
    import mlx.core as mx
    from mlx_lm import load

    manifest, adapter, signature = checked_adapter(out)
    test = checked_rows(out, manifest, "test")
    designs = {"base": None}
    signatures = {}
    if with_multiwoz:
        old_run = read_json(MULTIWOZ / "manifest.json")
        old_adapter = MULTIWOZ / "lora-3000" / "adapter"
        old_signature = adapter_signature(old_adapter)
        if old_run["model_snapshot"] != manifest["model_snapshot"]:
            raise ValueError("Адаптер MultiWOZ обучен на другом снимке модели.")
        if old_signature != read_json(old_adapter.parent / "selection.json")["adapter_sha256"]:
            raise ValueError("Адаптер MultiWOZ изменился после выбора чекпоинта.")
        designs["lora-multiwoz"] = str(old_adapter)
        signatures["lora-multiwoz"] = old_signature
    designs["lora-actions"] = str(adapter)
    signatures["lora-actions"] = signature

    settings = {
        "model": manifest["model"], "model_snapshot": manifest["model_snapshot"],
        **DECODING,
        "test_sha256": manifest["dataset_sha256"]["test"], "adapter_sha256": signatures, "scoring_version": 1,
    }
    suffix = "-with-multiwoz" if with_multiwoz else ""
    path = out / f"results{suffix}.json"
    if path.exists():
        state = read_json(path)
        if state["settings"] != settings:
            raise ValueError("Условия оценки изменились. Сохраните прежний файл результатов отдельно.")
    else:
        state = {"settings": settings, "results": {name: {} for name in designs}}
    for name, adapter in designs.items():
        results = state["results"][name]
        if all(row["id"] in results for row in test):
            continue
        model, tokenizer = load(manifest["model_path"], adapter_path=adapter)
        generate = candidate_generator(model, tokenizer, settings)
        for index, row in enumerate(test):
            if row["id"] in results:
                continue
            results[row["id"]] = evaluate_case(generate, tokenizer, row, index)
            write_json(path, state)
            if len(results) % 8 == 0 or len(results) == len(test):
                print(f"{name}: {len(results)}/{len(test)}", flush=True)
        del generate, model, tokenizer
        mx.clear_cache()
    report(out, suffix, state, test)


def report(out: Path, suffix: str, state: dict, test: list[dict]) -> None:
    results = state["results"]
    settings = state["settings"]
    metrics = ("valid_json", "action", "decision", "exact", "false_confirm")
    selection = read_json(out / "selection.json")
    best = selection["selected"]
    lines = [
        "# Бронирование по каталогу и статусу", "",
        f"Модель — `{settings['model']}`, снимок `{settings['model_snapshot']}`.",
        f"Для LoRA выбрана эпоха {best['epoch']}. "
        f"На валидации точных решений в нужном формате {best['exact']}/{selection['valid_examples']}.",
        "Все сравнения используют одинаковые тестовые входы и жадную генерацию.",
        "Решение засчитывается, если совпали действие и параметры. Полное совпадение также требует JSON заданной схемы. "
        "Текст реплики проверяется на наличие, его качество оценивается по примерам.", "",
        "| Модель | Формат JSON | Действие | Решение | Решение и формат | Ложное действие confirmed |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rows in results.items():
        values = [sum(row["scores"][metric] for row in rows.values()) for metric in metrics]
        denominators = [len(test)] * 4 + [sum(row["action"] != "confirmed" for row in test)]
        formatted = " | ".join(f"{value}/{total}" for value, total in zip(values, denominators, strict=True))
        lines.append(f"| {name} | {formatted} |")

    lines.extend(["", "## Точные решения по группам", "",
                  "| Группа | " + " | ".join(results) + " |",
                  "|---|" + "---:|" * len(results)])
    groups = {action: [row for row in test if row["action"] == action] for action in ACTIONS}
    groups["После изменения условий"] = [row for row in test if row["updated_slot"]]
    for label, cases in groups.items():
        cells = []
        for answers in results.values():
            successes = sum(answers[row["id"]]["scores"]["decision"] for row in cases)
            cells.append(f"{successes}/{len(cases)}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Примеры", "",
                  "Показаны первые два сценария каждого действия по идентификатору. "
                  "Все ответы сохранены в JSON результатов.", ""])
    for action in ACTIONS:
        for row in sorted(groups[action], key=lambda item: item["id"])[:2]:
            lines.extend([f"### {row['id']}", "", "**Каталог**", ""])
            for option in row["catalog"]:
                lines.append(f"- {option['id']} · {option['name']} · {option['area']} · {option['cuisine']} · "
                             f"{option['date']} {option['time']} · до {option['capacity']} гостей")
            lines.extend(["", f"Статус системы — `{json.dumps(row['status'], ensure_ascii=False)}`.", ""])
            for msg in row["messages"][1:-1]:
                role = "Клиент" if msg["role"] == "user" else "Оператор"
                lines.append(f"> **{role}** — {msg['content']}")
            expected = json.loads(row["messages"][-1]["content"])
            expected.pop("reply")
            lines.extend(["", f"Ожидаемое решение — `{json.dumps(expected, ensure_ascii=False)}`.", ""])
            for name, answers in results.items():
                answer = answers[row["id"]]["answer"] or "[пустой ответ]"
                lines.extend([f"**{name}**", "", *(f"> {line}" for line in answer.splitlines()), ""])
    destination = out / f"report{suffix}.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт — {destination}.")


def chat(out: Path, scenario_id: str, show_json: bool, raw: bool) -> None:
    from mlx_lm import load

    manifest, adapter, _ = checked_adapter(out)
    scenarios = checked_rows(out, manifest, "test")
    scenario = next((row for row in scenarios if row["id"] == scenario_id), None)
    if scenario is None:
        raise ValueError(f"Сценарий {scenario_id} отсутствует в test.jsonl.")
    system = scenario["messages"][0]
    model, tokenizer = load(manifest["model_path"], adapter_path=str(adapter))
    generate = candidate_generator(model, tokenizer, DECODING)
    history = []
    state = {}
    print("Симулятор бронирования. /reset очищает диалог, /exit завершает чат.\n")
    print(system["content"].removeprefix(SYSTEM).strip(), end="\n\n")
    while True:
        try:
            message = input("Ты> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message == "/exit":
            break
        if message == "/reset":
            history.clear()
            state.clear()
            print("История очищена.")
            continue
        if not message:
            continue
        user = {"role": "user", "content": message}
        prompt_user = user
        expected = None
        if not raw:
            update_request(state, message)
            expected = checked_decision(scenario, state, message)
            if summary := request_summary(state):
                prompt_user = {"role": "user", "content": f"{message}\nУсловия запроса: {summary}."}
        answer = generate(prompt_tokens(tokenizer, [system, *history, prompt_user]), SEED)
        prediction, _ = parse_answer(answer)
        speaker = "LoRA"
        if expected is not None and (prediction != expected or not score(answer, expected)["exact"]):
            prediction = expected
            answer = json.dumps(expected, ensure_ascii=False)
            speaker = "Симулятор"
        value = prediction.get("reply")
        reply = value.strip() if isinstance(value, str) and value.strip() else answer.strip()
        print(f"{speaker}> {(answer if show_json else reply) or '[пустой ответ]'}\n")
        if reply:
            history.extend([user, {"role": "assistant", "content": reply}])
            history = history[-12:]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, choices=(1, 2, 3), default=2)
    training.add_argument("--resume-from", type=int, metavar="STEP", help="Продолжить с весов последней эпохи.")
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--with-multiwoz", action="store_true",
                            help="Добавить LoRA с предыдущего эксперимента на 3 000 ответах.")
    interactive = commands.add_parser("chat", help="Поговорить с выбранным адаптером на вымышленном каталоге.")
    interactive.add_argument("--scenario", default="test-offer-001", help="Идентификатор сценария из test.jsonl.")
    interactive.add_argument("--json", action="store_true", help="Показывать весь ответ, включая действие и параметры.")
    interactive.add_argument("--raw", action="store_true", help="Показывать ответы адаптера без проверки симулятором.")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare(out)
            elif args.command == "train":
                train(out, args.epochs, args.resume_from)
            elif args.command == "chat":
                chat(out, args.scenario, args.json, args.raw)
            else:
                evaluate(out, args.with_multiwoz)
    except BlockingIOError:
        parser.exit(1, "Эксперимент уже открыт другой командой.\n")
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
