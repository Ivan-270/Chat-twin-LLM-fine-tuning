"""Эксперимент со стилем Хлестакова на открытом корпусе."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from urllib.request import urlopen

from dpo import GENERATION, adapter_signature, positive_int, prompt_tokens, read_json, sha256, write_json
from reply_ablation import MODEL, ROOT, evaluate_conditions, label, report, stage_file


SOURCE_COMMIT = "c7d05aedea4f3fc9d7cb47b03a7c9c7db87b9386"
SOURCE_URL = f"https://raw.githubusercontent.com/dracor-org/rusdracor/{SOURCE_COMMIT}/tei/gogol-revizor.xml"
SOURCE_SHA256 = "6a718689e4d0242151e14082477a8db0f085237c807fd5e9b07cd565fa8a0d39"
MODEL_REVISION = "50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b"
NOVEL_PROMPTS = ROOT / "finetune/revizor_prompts.jsonl"
TRANSFER_PROMPTS = ROOT / "finetune/revizor_transfer.jsonl"
NS = {"t": "http://www.tei-c.org/ns/1.0"}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"
ROLE = "hlestakov"
SYSTEM = (
    "Ты Иван Александрович Хлестаков. Отвечай по-русски одной репликой от его лица. "
    "Ты хвастлив, легко увлекаешься и склонен преувеличивать. "
    "Сохраняй живую разговорную речь XIX века и отвечай по ситуации."
)
WORD = re.compile(r"[^\W_]+")
HISTORY = 4
BATCH = 4
MAX_SEQUENCE = 768
SEED = 42
SPLITS = ("train", "valid", "test")


def speech_text(node: ET.Element) -> str:
    parts = [node.text or ""]
    for child in node:
        if child.tag.rsplit("}", 1)[-1] not in ("speaker", "stage"):
            parts.append(speech_text(child))
        parts.append(child.tail or "")
    return " ".join("".join(parts).split())


def examples_by_scene(xml: bytes, tokenizer) -> dict[str, list[dict]]:
    root = ET.fromstring(xml)
    names = {}
    for person in root.findall(".//t:listPerson/*", NS):
        name = person.find("t:persName", NS)
        if name is None:
            name = person.find("t:name", NS)
        if name is not None:
            names[person.attrib[XML_ID]] = " ".join(" ".join(name.itertext()).split())
    groups = {}
    for number, scene in enumerate(root.findall(".//t:body//t:div[@type='scene']", NS), 1):
        scene_id = f"scene-{number:02d}"
        speakers, history = [], []
        for index, speech in enumerate(scene.findall("t:sp", NS), 1):
            people = [who.lstrip("#") for who in speech.get("who", "").split()]
            text = speech_text(speech)
            if people == [ROLE] and history and speakers[-1] and ROLE not in speakers[-1] and len(WORD.findall(text)) >= 3:
                user = "\n".join(history[-HISTORY:])
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                            {"role": "assistant", "content": text}]
                if len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False)) <= MAX_SEQUENCE:
                    groups.setdefault(scene_id, []).append({"id": f"{scene_id}-{index}", "scene": scene_id,
                                                            "messages": messages})
            if text:
                speaker = " и ".join(names.get(who, who) for who in people) or "Собеседник"
                history.append(f"{speaker}: {text}")
                speakers.append(people)
    return groups


def split_scenes(groups: dict[str, list[dict]]) -> dict[str, list[dict]]:
    scenes = list(groups.values())
    random.Random(SEED).shuffle(scenes)
    if len(scenes) < 9:
        raise ValueError("Для валидации и теста нужны по четыре сцены и хотя бы одна сцена для обучения.")
    desired = max(BATCH, round(sum(map(len, scenes)) * 0.15))
    held_out = {}
    for split in ("valid", "test"):
        chosen = set(min(combinations(range(len(scenes)), 4),
                         key=lambda indexes: abs(desired - sum(len(scenes[i]) for i in indexes))))
        held_out[split] = [row for i, scene in enumerate(scenes) if i in chosen for row in scene]
        scenes = [scene for i, scene in enumerate(scenes) if i not in chosen]
    train = [row for scene in scenes for row in scene]
    return {"train": train, **held_out}


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def save_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare(args) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer

    path = args.out / "manifest.json"
    if path.exists():
        raise ValueError("Данные уже подготовлены. Для отдельного прогона укажите новый --out.")
    if args.xml:
        xml = args.xml.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=30) as response:
            xml = response.read(1_000_001)
    if hashlib.sha256(xml).hexdigest() != SOURCE_SHA256:
        raise ValueError("XML не совпадает с зафиксированной версией DraCor.")
    try:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL, revision=MODEL_REVISION,
                                       allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    groups = examples_by_scene(xml, tokenizer)
    splits = split_scenes(groups)
    train = splits["train"]
    random.Random(SEED).shuffle(train)
    if args.train_limit:
        train = train[:args.train_limit]
    splits["train"] = train[:len(train) // BATCH * BATCH]
    if len(splits["train"]) < BATCH or len(splits["valid"]) < BATCH or not splits["test"]:
        raise ValueError("После разбиения или --train-limit один из наборов слишком мал.")
    (args.out / "source.xml").write_bytes(xml)
    for split, rows in splits.items():
        save_jsonl(args.out / f"{split}.jsonl", rows)
    shutil.copyfile(NOVEL_PROMPTS, args.out / "novel.jsonl")
    counts = {split: {"examples": len(rows), "scenes": sorted({row["scene"] for row in rows})}
              for split, rows in splits.items()}
    write_json(path, {
        "source_url": SOURCE_URL, "source_sha256": SOURCE_SHA256, "source_commit": SOURCE_COMMIT,
        "source_credit": "Н. В. Гоголь, «Ревизор», издание RusDraCor (CC0 1.0)",
        "model": MODEL, "model_path": model_path, "model_snapshot": MODEL_REVISION,
        "seed": SEED, "eligible": sum(map(len, groups.values())), "splits": counts,
        "system_prompt": SYSTEM, "batch_size": BATCH, "history": HISTORY, "max_seq_length": MAX_SEQUENCE,
        "dataset_sha256": {name: sha256(args.out / f"{name}.jsonl") for name in (*SPLITS, "novel")},
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    })
    for split, count in counts.items():
        print(f"{split}: {count['examples']} примеров из {len(count['scenes'])} сцен.")


def checked_rows(out: Path, manifest: dict, split: str) -> list[dict]:
    path = out / f"{split}.jsonl"
    if sha256(path) != manifest["dataset_sha256"][split]:
        raise ValueError(f"Подготовленный файл {split}.jsonl изменился.")
    return load_jsonl(path)


def train(args) -> None:
    out = args.out
    manifest = read_json(out / "manifest.json")
    examples = len(checked_rows(out, manifest, "train"))
    validation = checked_rows(out, manifest, "valid")
    train_lora(out, manifest, examples, validation, args.epochs)


def train_lora(out: Path, manifest: dict, examples: int, validation: list[dict], epochs: int) -> None:
    steps = fit_lora(out, manifest, examples, len(validation), epochs)
    if (out / "selection.json").exists():
        print("Чекпоинт уже выбран. См. selection.json.")
    else:
        select_checkpoint(out, manifest, validation, epochs, steps)


def fit_lora(out: Path, manifest: dict, examples: int, valid_count: int, epochs: int,
             *, max_seq_length: int = MAX_SEQUENCE) -> int:
    import yaml

    steps = examples // BATCH
    directory = out / "training"
    complete = directory / "complete.json"
    if complete.exists():
        if read_json(complete)["epochs"] != epochs:
            raise ValueError("Количество эпох отличается. Для нового обучения укажите новый --out.")
    else:
        if directory.exists():
            raise ValueError("В training есть незавершённая попытка. Сохраните её под другим именем.")
        config = yaml.safe_load((ROOT / "finetune/lora_qwen3_4b_v2.yaml").read_text(encoding="utf-8"))
        total = epochs * steps
        warmup = min(5, total // 10)
        config.update(model=manifest["model_path"], data=str(out), adapter_path=str(directory),
                      iters=total, train=True, test=False, seed=SEED, batch_size=BATCH,
                      max_seq_length=max_seq_length, num_layers=8, lora_parameters={"rank": 8, "scale": 2.0, "dropout": 0.05},
                      save_every=steps, steps_per_eval=steps, steps_per_report=min(10, steps),
                      val_batches=valid_count // BATCH, learning_rate=5e-5,
                      lr_schedule={"name": "cosine_decay", "warmup": warmup, "arguments": [5e-5, total - warmup, 1e-5]})
        directory.mkdir()
        config_path = directory / "train_config.json"
        write_json(config_path, config)
        run_lora(config_path, directory / "train.log")
        write_json(complete, {"epochs": epochs, "steps_per_epoch": steps})
    return steps


def run_lora(config_path: Path, log_path: Path) -> None:
    command = [str(ROOT / ".venv/bin/mlx_lm.lora"), "--config", str(config_path)]
    with log_path.open("a", encoding="utf-8") as log, subprocess.Popen(
        command, env={**os.environ, "PYTHONUNBUFFERED": "1"}, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if process.wait():
            raise ValueError(f"Обучение завершилось с ошибкой. Подробности в {log_path}.")


def select_checkpoint(out: Path, manifest: dict, validation: list[dict], epochs: int, steps: int) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from dpo_train import sequence_logp

    training = out / "training"
    model, tokenizer = load(manifest["model_path"], adapter_path=str(training))
    inputs, target_count = [], 0
    for row in validation:
        messages = row["messages"]
        prefix = prompt_tokens(tokenizer, messages[:-1])
        target = tokenizer.encode(messages[-1]["content"], add_special_tokens=False) + [tokenizer.eos_token_id]
        inputs.append((mx.array(prefix + target), len(prefix)))
        target_count += len(target)
    scores = []
    for epoch in range(1, epochs + 1):
        name = f"{epoch * steps:07d}_adapters.safetensors"
        checkpoint = training / name
        model.load_weights(str(checkpoint), strict=False)
        nll = -math.fsum(sequence_logp(model, tokens, offset).item() for tokens, offset in inputs) / target_count
        if not math.isfinite(nll):
            raise ValueError(f"Получен неконечный NLL на эпохе {epoch}.")
        scores.append({"epoch": epoch, "steps": epoch * steps, "nll": nll, "checkpoint": name})
        print(f"Эпоха {epoch}: общий validation NLL {nll:.4f}", flush=True)
    best = min(scores, key=lambda score: score["nll"])
    write_json(out / "selection.json", {"valid_examples": len(validation), "scores": scores, "selected": best,
                                        "adapter_sha256": save_selected_adapter(out, best["checkpoint"])})


def save_selected_adapter(out: Path, checkpoint: str) -> dict:
    training = out / "training"
    adapter = out / "adapter"
    adapter.mkdir(exist_ok=True)
    shutil.copyfile(training / "adapter_config.json", adapter / "adapter_config.json")
    shutil.copyfile(training / checkpoint, adapter / "adapters.safetensors")
    return adapter_signature(adapter)


def checked_adapter(out: Path) -> tuple[dict, Path, dict]:
    manifest = read_json(out / "manifest.json")
    adapter = out / "adapter"
    signature = adapter_signature(adapter)
    if signature != read_json(out / "selection.json")["adapter_sha256"]:
        raise ValueError("Сохранённый адаптер изменился.")
    return manifest, adapter, signature


def evaluate(args) -> None:
    out = args.out
    manifest, adapter, signature = checked_adapter(out)
    for phase in ("scenes", "novel"):
        split = "test" if phase == "scenes" else "novel"
        rows = checked_rows(out, manifest, split)
        examples = []
        for row in rows:
            if phase == "scenes":
                prompt = row["messages"][-2]["content"]
                messages = row["messages"]
            else:
                prompt = row["prompt"]
                messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            meta = {"id": row["id"], "session": row.get("scene", row["id"]), "anchor": prompt, "review_context": []}
            examples.append((meta, {"standard": messages}))
        settings = {
            "phase": phase, "split": split, "n": len(examples), "seed": SEED,
            "title": "Хлестаков — сцены пьесы" if phase == "scenes" else "Хлестаков — новые ситуации",
            "group_unit": "сцен" if phase == "scenes" else "ситуаций",
            "has_reference": phase == "scenes", "model": MODEL, "model_snapshot": MODEL_REVISION,
            "conditions": {"base": {"context": "standard", "adapter": None},
                           "lora": {"context": "standard", "adapter": str(adapter), "adapter_sha256": signature}},
            "generation": GENERATION, "max_new_tokens": 96, "input_sha256": manifest["dataset_sha256"][split],
        }
        evaluate_conditions(out, manifest["model_path"], settings, examples)


def evaluate_transfer(out: Path) -> None:
    manifest, adapter, signature = checked_adapter(out)
    rows = load_jsonl(TRANSFER_PROMPTS)
    system = {"role": "system", "content": manifest["system_prompt"]}
    examples = []
    for row in rows:
        prompt = row["prompt"]
        history = "\n".join(row["history"])
        meta = {"id": row["id"], "session": row["id"], "anchor": prompt,
                "review_context": [system, {"role": "user", "content": history}]}
        examples.append((meta, {
            "short": [system, {"role": "user", "content": prompt}],
            "full": [system, {"role": "user", "content": history + "\n" + prompt}],
        }))
    conditions = {
        f"{name}/{context}": {
            "context": context, "adapter": str(adapter) if name == "lora" else None,
            **({"adapter_sha256": signature} if name == "lora" else {}),
        }
        for name in ("base", "lora") for context in ("short", "full")
    }
    settings = {
        "phase": "transfer", "split": "new_multiturn_scenarios", "n": len(examples), "seed": SEED + 1,
        "title": "Хлестаков — перенос на новые диалоги", "group_unit": "ситуаций", "has_reference": False,
        "model": MODEL, "model_snapshot": MODEL_REVISION, "conditions": conditions, "generation": GENERATION,
        "max_new_tokens": 96, "input_sha256": sha256(TRANSFER_PROMPTS),
        "notes": ["short видит последнюю реплику. full получает те же входные данные и три предыдущие реплики.",
                  "При разметке предыстория показывается для всех ответов. Совпавшие ответы получают общий голос."],
    }
    evaluate_conditions(out, manifest["model_path"], settings, examples)


def label_transfer(out: Path, model: str) -> None:
    source = read_json(stage_file(out, "transfer"))
    if not source["complete"]:
        raise ValueError("Сначала завершите revizor.py transfer.")
    phase = f"transfer-{model}"
    destination = stage_file(out, phase)
    names = (f"{model}/short", f"{model}/full")
    settings = {
        **source["settings"], "phase": phase, "title": f"Хлестаков — эффект предыстории для {model}",
        "conditions": {name: source["settings"]["conditions"][name] for name in names},
    }
    if destination.exists():
        if read_json(destination)["settings"] != settings:
            raise ValueError("Условия разметки изменились. Используйте отдельный --out.")
    else:
        rows = [
            {**row, "outputs": {name: row["outputs"][name] for name in names}, "votes": {}}
            for row in source["rows"]
        ]
        write_json(destination, {"settings": settings, "complete": True, "rows": rows})
    label(out, phase)


def publish(out: Path) -> None:
    state = read_json(stage_file(out, "novel"))
    rows = state["rows"]
    if not state["complete"] or any(not {"relevance", "style"} <= row["votes"].keys() for row in rows):
        raise ValueError("Сначала завершите слепую разметку новых ситуаций.")
    report(out, "novel", state)
    manifest = read_json(out / "manifest.json")
    selection = read_json(out / "selection.json")
    evaluation = read_json(out / "report-scenes.json")["groups"]["all"]
    review = read_json(out / "report-novel.json")["groups"]["all"]
    destination = out / "demo"
    destination.mkdir(exist_ok=True)
    lines = [
        "# Хлестаков в новых ситуациях", "",
        f"Обучающие реплики — {manifest['source_credit']}. [Зафиксированный XML]({manifest['source_url']})", "",
        f"Модель — `{manifest['model']}`, снимок `{manifest['model_snapshot']}`. "
        f"Эпоха {selection['selected']['epoch']} выбрана на валидации.", "",
        f"NLL на {evaluation['examples']} репликах из отложенных сцен — "
        f"{evaluation['scores']['base']['nll']:.4f} у базовой модели и {evaluation['scores']['lora']['nll']:.4f} у LoRA.", "",
        "| Критерий | Qwen | LoRA | Ничьи | Оба плохие |", "|---|---:|---:|---:|---:|",
    ]
    for criterion, title in (("relevance", "Уместность"), ("style", "Сходство стиля")):
        votes = review["votes"][criterion]
        lines.append(f"| {title} | {votes.get('base', 0)} | {votes.get('lora', 0)} | "
                     f"{votes.get('tie', 0)} | {votes.get('both_bad', 0)} |")
    lines.extend(["", "Базовая Qwen и LoRA получали одинаковое описание персонажа. Ситуации написаны для этого прогона.",
                  "", f"> {manifest['system_prompt']}", ""])
    examples = []
    for row in rows:
        answers = {name: result["answer"] for name, result in row["outputs"].items()}
        examples.append({"id": row["id"], "prompt": row["anchor"], "answers": answers, "votes": row["votes"]})
        lines.extend([f"## Ситуация {row['id']}", "", f"> {row['anchor']}", ""])
        for name, title in (("base", "Базовая Qwen"), ("lora", "LoRA")):
            text = answers[name] or "[пустой ответ]"
            lines.extend([f"**{title}**", "", *(f"> {line}" for line in text.splitlines()), ""])
    (destination / "demo.md").write_text("\n".join(lines), encoding="utf-8")
    save_jsonl(destination / "examples.jsonl", examples)
    print(f"Демо — {destination / 'demo.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/public-revizor")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--xml", type=Path, help="Локальная копия зафиксированного XML.")
    prep.add_argument("--train-limit", type=positive_int, help="Ограничение размера train для пробного запуска.")
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, choices=(1, 2, 3), default=3)
    commands.add_parser("evaluate")
    commands.add_parser("label")
    commands.add_parser("export")
    commands.add_parser("transfer", help="Сравнить модели на новых ситуациях с предысторией и без неё.")
    review = commands.add_parser("label-transfer", help="Вслепую сравнить ответ с предысторией и без неё.")
    review.add_argument("--model", choices=("base", "lora"), default="lora")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with (args.out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare(args)
            elif args.command == "train":
                train(args)
            elif args.command == "evaluate":
                evaluate(args)
            elif args.command == "label":
                label(args.out, "novel")
            elif args.command == "transfer":
                evaluate_transfer(args.out)
            elif args.command == "label-transfer":
                label_transfer(args.out, args.model)
            else:
                publish(args.out)
    except BlockingIOError:
        parser.exit(1, "Эксперимент уже открыт другой командой.\n")
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
