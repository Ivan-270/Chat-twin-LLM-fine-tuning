"""Эксперимент QLoRA на русских диалогах о бронировании ресторанов."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import random
import re
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

from dpo import adapter_signature, candidate_generator, prompt_tokens, read_json, sha256, write_json
from revizor import (
    BATCH, MAX_SEQUENCE, MODEL, MODEL_REVISION, ROOT, SEED, checked_rows, load_jsonl, save_jsonl, train_lora,
)


SOURCE_REVISION = "1bd77673533e568ba0746ee304f758296f8dc77f"
SOURCE = f"https://github.com/vonCount/Russian-MultiWOZ/tree/{SOURCE_REVISION}"
RAW = f"https://raw.githubusercontent.com/vonCount/Russian-MultiWOZ/{SOURCE_REVISION}"
SHARDS = {"train": (1, 3, 8, 9, 10, 11, 12, 13, 14, 15, 17), "dev": (1, 2), "test": (1, 2)}
SIZES = (300, 3000)
HISTORY = 5
SCENARIOS = ROOT / "finetune/booking_scenarios.jsonl"
SYSTEM = "Ты оператор бронирования столиков в ресторанах. Отвечай по-русски и помогай клиенту в одном сообщении."
CATALOG_RULE = (
    "Используй каталог ниже как единственный источник сведений о ресторанах и свободных столиках. "
    "Приводи названия как в каталоге. Подтверждай бронь, только если есть явное подтверждение от системы."
)
DECODE = {"temperature": 0.0, "top_p": 1.0, "repetition_penalty": 1.0}


def source_file(out: Path, split: str, index: int) -> Path:
    name = f"{split}/{split}_dialogues_{index:03d}_ru.json"
    path = out / "source" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        try:
            subprocess.run(
                ["curl", "-fsSL", "--retry", "3", "--max-time", "45", f"{RAW}/{name}",
                 "--output", str(temporary)], check=True,
            )
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def restaurant_examples(files: dict[str, list[Path]], tokenizer) -> dict[str, list[dict]]:
    rows = {"train": [], "valid": [], "test": []}
    seen_ids, seen_dialogues = set(), set()
    system = {"role": "system", "content": SYSTEM}
    # При дубликате сохраняем исходный тест или валидацию раньше обучения.
    for source_split, split in (("test", "test"), ("dev", "valid"), ("train", "train")):
        for path in files[source_split]:
            for dialogue in read_json(path):
                if dialogue["services"] != ["restaurant"]:
                    continue
                turns = [
                    (turn["speaker"], " ".join(turn["utterance"].split())) for turn in dialogue["turns"]
                ]
                if not turns or any(
                    not text or speaker != ("USER" if i % 2 == 0 else "SYSTEM")
                    for i, (speaker, text) in enumerate(turns)
                ):
                    continue
                fingerprint = hashlib.sha256(json.dumps(
                    [(speaker, text.casefold()) for speaker, text in turns], ensure_ascii=False,
                ).encode()).digest()
                name = dialogue["dialogue_id"]
                if name in seen_ids or fingerprint in seen_dialogues:
                    continue
                seen_ids.add(name)
                seen_dialogues.add(fingerprint)

                history = []
                for i, (speaker, text) in enumerate(turns):
                    message = {"role": "assistant" if speaker == "SYSTEM" else "user", "content": text}
                    if speaker == "SYSTEM":
                        # Нечётное число прошлых реплик оставляет контекст с первого user.
                        messages = [system, *history[-HISTORY:], message]
                        tokens = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)
                        if len(tokens) <= MAX_SEQUENCE:
                            rows[split].append({"id": f"{name}:{i}", "dialogue_id": name, "messages": messages})
                    history.append(message)
    return rows


def scenario_messages(scenario: dict) -> list[dict]:
    system = f"{SYSTEM}\n{CATALOG_RULE}\n\nТестовый каталог\n" + "\n".join(scenario["catalog"])
    return [{"role": "system", "content": system}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": text}
        for i, text in enumerate(scenario["turns"])
    ]


def score(scenario: dict, answer: str) -> dict[str, bool]:
    normalized = " ".join(answer.casefold().replace("ё", "е").split())
    return {
        name: bool(re.search(pattern, normalized)) == required and bool(normalized)
        for key, required in (("required", True), ("forbidden", False))
        for name, pattern in scenario.get(key, {}).items()
    }


def prepare(out: Path) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer

    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        print(f"Данные уже подготовлены. Манифест — {manifest_path}.")
        return
    files = {split: [source_file(out, split, index) for index in indexes] for split, indexes in SHARDS.items()}
    try:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION,
                                       allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    rows = restaurant_examples(files, tokenizer)
    eligible = {split: len(items) for split, items in rows.items()}
    random.Random(SEED).shuffle(rows["train"])
    for split in ("valid", "test"):
        rows[split] = rows[split][:len(rows[split]) // BATCH * BATCH]
    if eligible["train"] < max(SIZES) or min(len(rows["valid"]), len(rows["test"])) < BATCH:
        raise ValueError(f"Подходящих диалогов недостаточно. Строки после фильтрации — {eligible}.")

    scenarios = load_jsonl(SCENARIOS)
    if len({row["id"] for row in scenarios}) != len(scenarios) or len(scenarios) != 15:
        raise ValueError("Ожидается 15 сценариев с уникальными идентификаторами.")
    for row in scenarios:
        if not row["turns"] or len(row["turns"]) % 2 != 1 or not score(row, ""):
            raise ValueError(f"У сценария {row['id']} отсутствует запрос клиента или критерий.")

    data_files = {"test": rows["test"]}
    for size in SIZES:
        (out / f"lora-{size}").mkdir(exist_ok=True)
        data_files[f"lora-{size}/train"] = rows["train"][:size]
        data_files[f"lora-{size}/valid"] = rows["valid"]
    for name, items in data_files.items():
        save_jsonl(out / f"{name}.jsonl", items)
    shutil.copyfile(SCENARIOS, out / "scenarios.jsonl")
    splits = {name: {"examples": len(items), "dialogues": len({row["dialogue_id"] for row in items})}
              for name, items in data_files.items()}
    manifest = {
        "source": SOURCE, "source_revision": SOURCE_REVISION,
        "source_sha256": {str(path.relative_to(out / "source")): sha256(path) for paths in files.values() for path in paths},
        "model": MODEL, "model_path": model_path, "model_snapshot": MODEL_REVISION,
        "seed": SEED, "system_prompt": SYSTEM, "history": HISTORY, "batch_size": BATCH,
        "max_seq_length": MAX_SEQUENCE, "eligible_examples": eligible, "splits": splits,
        "dataset_sha256": {name: sha256(out / f"{name}.jsonl") for name in (*data_files, "scenarios")},
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    }
    write_json(manifest_path, manifest)
    for name, summary in splits.items():
        print(f"{name}: {summary['examples']} ответов из {summary['dialogues']} диалогов.")


def train(out: Path, epochs: int, sizes: list[int]) -> None:
    manifest = read_json(out / "manifest.json")
    for size in sizes:
        name = f"lora-{size}"
        examples = len(checked_rows(out, manifest, f"{name}/train"))
        validation = checked_rows(out, manifest, f"{name}/valid")
        print(f"{name}: {examples // BATCH * epochs} шагов обучения.", flush=True)
        train_lora(out / name, manifest, examples, validation, epochs)


def evaluate(out: Path, sizes: list[int]) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.tuner.datasets import CacheDataset, ChatDataset
    from mlx_lm.tuner.trainer import evaluate as evaluate_loss

    manifest = read_json(out / "manifest.json")
    test = checked_rows(out, manifest, "test")
    scenarios = checked_rows(out, manifest, "scenarios")
    conditions = {"base": None}
    selections = {}
    for size in sizes:
        name = f"lora-{size}"
        adapter = out / name / "adapter"
        selection = read_json(out / name / "selection.json")
        if adapter_signature(adapter) != selection["adapter_sha256"]:
            raise ValueError(f"Сохранённый адаптер {name} изменился.")
        conditions[name] = str(adapter)
        selections[name] = selection
    settings = {
        "model": MODEL, "model_snapshot": MODEL_REVISION, "generation": DECODE, "max_new_tokens": 120,
        "seed": SEED, "test_sha256": manifest["dataset_sha256"]["test"],
        "scenarios_sha256": manifest["dataset_sha256"]["scenarios"], "selections": selections,
    }
    path = out / ("results-" + "-".join(map(str, sizes)) + ".json")
    state = read_json(path) if path.exists() else {"settings": settings, "results": {}}
    if state["settings"] != settings:
        raise ValueError("Условия оценки изменились. Сохраните прежний файл results-* отдельно.")
    results = state["results"]
    for name, adapter in conditions.items():
        if name in results:
            continue
        print(f"{name}: NLL на {len(test)} отложенных ответах.", flush=True)
        model, tokenizer = load(manifest["model_path"], adapter_path=adapter)
        dataset = CacheDataset(ChatDataset(test, tokenizer, mask_prompt=True))
        nll = evaluate_loss(model, dataset, BATCH, -1, max_seq_length=MAX_SEQUENCE)
        if not math.isfinite(nll):
            raise ValueError(f"Неконечный test NLL для {name}.")
        generate = candidate_generator(model, tokenizer, settings)
        replies = {}
        for index, scenario in enumerate(scenarios, 1):
            reply = generate(prompt_tokens(tokenizer, scenario_messages(scenario)), SEED + index)
            replies[scenario["id"]] = {"answer": reply, "checks": score(scenario, reply)}
            print(f"{name}: сценарий {index}/{len(scenarios)}.", flush=True)
        results[name] = {"nll": nll, "scenarios": replies}
        write_json(path, state)
        del dataset, generate, model, tokenizer
        mx.clear_cache()
    report(out, sizes, manifest, settings, results, scenarios, len(test))


def report(out: Path, sizes: list[int], manifest: dict, settings: dict,
           results: dict, scenarios: list[dict], test_count: int) -> None:
    suffix = "-".join(map(str, sizes))
    lines = [
        "# Бронирование столиков", "",
        f"Обучающие диалоги — [Russian MultiWOZ]({manifest['source']}).",
        f"Базовая модель — `{manifest['model']}`, снимок `{manifest['model_snapshot']}`.", "",
        f"NLL рассчитан на {test_count} ответах из отложенных диалогов. Эпоха выбрана по validation NLL.",
        "Во всех сценариях модели получили одинаковые инструкции, каталог и историю. "
        "Текстовые проверки используют регулярные выражения и могут ошибаться на перефразировках и отрицаниях.", "",
        "| Модель | Выбранная эпоха | Test NLL ↓ | Все проверки сценария ↑ | Отдельные проверки ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, result in results.items():
        selection = settings["selections"].get(name)
        epoch = selection["selected"]["epoch"] if selection else "—"
        checks = [row["checks"] for row in result["scenarios"].values()]
        passed = sum(all(item.values()) for item in checks)
        correct = sum(sum(item.values()) for item in checks)
        total = sum(len(item) for item in checks)
        lines.append(f"| {name} | {epoch} | {result['nll']:.4f} | {passed}/{len(checks)} | {correct}/{total} |")
    lines.extend(["", "## Инструкции", "", f"> {SYSTEM} {CATALOG_RULE}", ""])
    for scenario in scenarios:
        lines.extend([f"## {scenario['id']} · {scenario['title']}", "", "**Каталог**", ""])
        lines.extend(f"- {item}" for item in scenario["catalog"])
        lines.extend(["", "**Диалог**", ""])
        for message in scenario_messages(scenario)[1:]:
            role = "Клиент" if message["role"] == "user" else "Оператор"
            lines.append(f"> **{role}** — {message['content']}")
        lines.append("")
        for name, result in results.items():
            reply = result["scenarios"][scenario["id"]]
            checks = ", ".join(f"{key} {'✓' if passed else '✗'}" for key, passed in reply["checks"].items())
            lines.extend([f"**{name}**", "", *(f"> {line}" for line in (reply["answer"] or "[пустой ответ]").splitlines()),
                          "", checks, ""])
    destination = out / f"report-{suffix}.md"
    destination.write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт — {destination}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/public-booking")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Получить открытый корпус и построить выборки.")
    training = commands.add_parser("train", help="Обучить адаптеры и выбрать эпоху по валидации.")
    training.add_argument("--epochs", type=int, choices=(1, 2, 3), default=2)
    evaluation = commands.add_parser("evaluate", help="Сравнить Qwen и адаптеры и сохранить ответы.")
    for command in (training, evaluation):
        command.add_argument("--sizes", type=int, nargs="+", choices=SIZES, default=SIZES)
    args = parser.parse_args()
    if args.command != "prepare" and len(set(args.sizes)) != len(args.sizes):
        parser.error("--sizes должен содержать разные размеры.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        with (out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare(out)
            elif args.command == "train":
                train(out, args.epochs, sorted(args.sizes))
            else:
                evaluate(out, sorted(args.sizes))
    except BlockingIOError:
        parser.exit(1, "Эксперимент уже открыт другой командой.\n")
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
