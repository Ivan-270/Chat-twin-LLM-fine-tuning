"""Локальный эксперимент DPO. Инструкция по запуску в DPO.md."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import random
from collections import Counter
from importlib.metadata import version
from pathlib import Path


DEFAULT_RUN = Path("data/dpo/pilot-01")
DEFAULT_DATASET = Path("data/processed_v2")
DEFAULT_ADAPTER = Path("adapters/eval/v2-700")
ADAPTER_FILES = ("adapter_config.json", "adapters.safetensors")
GENERATION = {"temperature": 0.8, "top_p": 0.95, "repetition_penalty": 1.1}
VOTES = {"a": "A", "b": "B", "t": "tie", "x": "both_bad"}
QUESTIONS = {
    "preference": "Какой ответ уместнее, а при равной уместности — ближе по стилю?",
    "relevance": "Какой ответ лучше продолжает разговор?",
    "style": "Какой ответ больше похож на автора по манере письма?",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def adapter_signature(path: Path) -> dict:
    return {name: sha256(path / name) for name in ADAPTER_FILES}


def load_sft(manifest: dict):
    from mlx_lm import load

    adapter = Path(manifest["sft_adapter"])
    if adapter_signature(adapter) != manifest["sft_sha256"]:
        raise ValueError("Исходный адаптер изменился. Восстановите его или создайте новый запуск --run.")
    return load(manifest["model_path"], adapter_path=str(adapter))


def prompt_tokens(tokenizer, messages: list[dict]) -> list[int]:
    from chat import build_prompt

    return tokenizer.encode(build_prompt(tokenizer, messages), add_special_tokens=False)


def candidate_generator(model, tokenizer, manifest: dict):
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    from chat import clean_reply

    decoding = manifest["generation"]
    sampler = make_sampler(temp=decoding["temperature"], top_p=decoding["top_p"])
    processors = make_logits_processors(repetition_penalty=decoding["repetition_penalty"])

    def sample(tokens: list[int], seed: int) -> str:
        mx.random.seed(seed)
        output = generate(
            model, tokenizer, prompt=tokens, max_tokens=manifest["max_new_tokens"],
            sampler=sampler, logits_processors=processors, verbose=False,
        )
        return clean_reply(output)

    return sample


def stage_path(run: Path, split: str, trial: Path | None = None) -> Path:
    return (trial if trial is not None else run) / f"pairs-{split}.json"


def prior_contexts(run: Path, split: str) -> set[str]:
    splits = ("train", "valid", "test")
    earlier = splits[:splits.index(split)]
    return {
        row["id"]
        for name in earlier
        for row in read_json(stage_path(run, name))["rows"]
        if row["status"] == "pair"
    }


def collect(
    run: Path, manifest: dict, split: str, count: int, model, tokenizer, trial: Path | None = None,
) -> None:
    import mlx.core as mx

    path = stage_path(run, split, trial)
    source = Path(manifest["dataset"]) / f"{split}.jsonl"
    source_sha = sha256(source)
    weights_path = trial / "adapter" / "adapters.safetensors" if trial is not None else None
    weights_sha = sha256(weights_path) if weights_path is not None else None
    settings = {"split": split, "target": count, "source_sha256": source_sha, "dpo_sha256": weights_sha}
    if split != "test" and source_sha != manifest["source_sha256"][split]:
        raise ValueError(f"Датасет {split} изменился после начала эксперимента.")
    state = read_json(path) if path.exists() else {**settings, "rows": [], "complete": False}
    if any(state[key] != value for key, value in settings.items()):
        raise ValueError(f"Параметры или данные {split} изменились. Используйте новый запуск или попытку.")
    if state["complete"]:
        return

    with source.open(encoding="utf-8") as file:
        rows = [(number, line) for number, line in enumerate(file, 1) if line.strip()]
    split_seed = manifest["seed"] + ("train", "valid", "test").index(split)
    random.Random(split_seed).shuffle(rows)
    seen = prior_contexts(run, split)
    seen.update(row["id"] for row in state["rows"] if row["status"] in ("pair", "identical", "empty"))
    paired = sum(row["status"] == "pair" for row in state["rows"])
    sample = candidate_generator(model, tokenizer, manifest)
    if weights_path is not None:
        sft = mx.load(str(Path(manifest["sft_adapter"]) / "adapters.safetensors"))
        dpo = mx.load(str(weights_path))
        if set(sft) != set(dpo):
            raise ValueError("Наборы параметров SFT и DPO различаются.")

    for number, line in rows[len(state["rows"]):]:
        if paired >= count:
            break
        messages = json.loads(line)["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant" or messages[-2]["role"] != "user":
            raise ValueError(f"Некорректная структура сообщения в {split}.jsonl, строка {number}.")
        context = messages[:-1]
        context_id = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
        entry = {"id": context_id, "source_line": number}
        if context_id in seen:
            entry["status"] = "duplicate_context"
        elif len(tokens := prompt_tokens(tokenizer, context)) > manifest["max_context_tokens"]:
            entry["status"] = "context_too_long"
        else:
            seen.add(context_id)
            seed = split_seed * 1_000_003 + 3 * number
            if weights_path is None:
                answers = [sample(tokens, seed), sample(tokens, seed + 1)]
                origins = ["sample_1", "sample_2"]
            else:
                model.load_weights(list(sft.items()), strict=False)
                first = sample(tokens, seed)
                try:
                    model.load_weights(list(dpo.items()), strict=False)
                    second = sample(tokens, seed)
                finally:
                    model.load_weights(list(sft.items()), strict=False)
                answers, origins = [first, second], ["sft", "dpo"]

            if split != "test" and (not all(answers) or answers[0] == answers[1]):
                entry["status"] = "identical" if all(answers) else "empty"
            else:
                if random.Random(seed + 2).getrandbits(1):
                    answers.reverse()
                    origins.reverse()
                votes = {}
                if split == "test" and answers[0] == answers[1]:
                    result = "tie" if answers[0] else "both_bad"
                    votes = dict.fromkeys(("relevance", "style"), result)
                entry.update(
                    status="pair", context=context, answers=answers, origins=origins, votes=votes,
                    automatic=bool(votes), seed=seed,
                )
                paired += 1
                print(f"{split}: {paired}/{count}", flush=True)
        state["rows"].append(entry)
        write_json(path, state)

    state["complete"] = True
    write_json(path, state)
    if paired < count:
        print(f"{split}: доступно {paired} из {count} запрошенных пар.")


def prepare(args) -> None:
    from mlx_lm.utils import _download

    manifest_path = args.run / "manifest.json"
    dataset, adapter = args.dataset.resolve(), args.adapter.resolve()
    if not dataset.is_dir() or not all((dataset / f"{split}.jsonl").is_file() for split in ("train", "valid")):
        raise ValueError("Нужна папка с подготовленными train.jsonl и valid.jsonl.")
    config = read_json(adapter / "adapter_config.json")
    settings = {
        "dataset": str(dataset), "sft_adapter": str(adapter), "sft_sha256": adapter_signature(adapter),
        "source_sha256": {split: sha256(dataset / f"{split}.jsonl") for split in ("train", "valid")},
        "base_model": config["model"], "seed": args.seed, "train_pairs": args.train_pairs,
        "valid_pairs": args.valid_pairs, "max_context_tokens": args.max_context_tokens,
        "max_new_tokens": args.max_new_tokens, "generation": GENERATION,
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    }
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if any(manifest[key] != value for key, value in settings.items()):
            raise ValueError("Параметры запуска изменились. Повторите прежнюю команду или выберите другой --run.")
    else:
        model_path = _download(config["model"]).resolve()
        manifest = {**settings, "model_path": str(model_path), "model_snapshot": model_path.name}
        write_json(manifest_path, manifest)
    model, tokenizer = load_sft(manifest)
    for split in ("train", "valid"):
        collect(args.run, manifest, split, manifest[f"{split}_pairs"], model, tokenizer)


def choose_trial(run: Path, number: int | None) -> Path:
    parent = run / "trials"
    if number is not None:
        trial = parent / f"{number:03d}"
        if (trial / "training.json").exists():
            return trial
    else:
        completed = [path.parent for path in parent.glob("*/training.json")]
        if completed:
            return max(completed, key=lambda path: int(path.name))
    raise ValueError("Сначала завершите обучение командой train.")


def label_stage(path: Path, split: str) -> None:
    state = read_json(path)
    if not state["complete"]:
        raise ValueError("Сначала завершите генерацию пар.")
    pairs = [row for row in state["rows"] if row["status"] == "pair"]
    questions = ("relevance", "style") if split == "test" else ("preference",)
    for index, pair in enumerate(pairs, 1):
        pending = [question for question in questions if question not in pair["votes"]]
        if not pending:
            continue
        print(f"\n[{split} {index}/{len(pairs)}]")
        for message in pair["context"]:
            if message["role"] != "system":
                print(f"{message['role']}> {message['content']}")
        for label, answer in zip(("A", "B"), pair["answers"]):
            print(f"\n{label}\n{answer or '[пустой ответ]'}")
        for question in pending:
            print(f"\n{QUESTIONS[question]}")
            while True:
                try:
                    choice = input("a/b — выбор, t — оба подходят, x — оба плохие, q — выход: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                if choice == "q":
                    return
                if choice in VOTES:
                    pair["votes"][question] = VOTES[choice]
                    write_json(path, state)
                    break
    print(f"{split}: разметка завершена.")


def stage_counts(state: dict, questions: tuple[str, ...]) -> dict:
    rows = [row for row in state["rows"] if row["status"] == "pair"]
    metrics = {}
    for question in questions:
        tally = Counter()
        for row in rows:
            vote = row["votes"].get(question)
            if vote in ("A", "B") and question != "preference":
                vote = row["origins"]["AB".index(vote)]
            tally[vote or "pending"] += 1
        outcomes = ("A", "B") if question == "preference" else ("dpo", "sft")
        keys = (*outcomes, "tie", "both_bad", "pending")
        metrics[question] = {key: tally[key] for key in keys}
    return {
        "requested": state["target"], "generated": len(rows),
        "identical_nonempty": sum(row["automatic"] and bool(row["answers"][0]) for row in rows),
        "both_empty": sum(row["automatic"] and not row["answers"][0] for row in rows),
        "skipped": dict(Counter(row["status"] for row in state["rows"] if row["status"] != "pair")),
        "votes": metrics,
    }


def report(run: Path, trial: Path) -> None:
    manifest = read_json(run / "manifest.json")
    training = read_json(trial / "training.json")
    splits = {
        split: stage_counts(read_json(stage_path(run, split)), ("preference",))
        for split in ("train", "valid")
    }
    test_path = stage_path(run, "test", trial)
    if test_path.exists():
        splits["test"] = stage_counts(read_json(test_path), ("relevance", "style"))
    metadata = {key: manifest[key] for key in (
        "base_model", "model_snapshot", "seed", "max_context_tokens", "max_new_tokens", "generation", "packages",
    )}
    metadata["sft_checkpoint"] = Path(manifest["sft_adapter"]).name
    metadata["sft_sha256"] = manifest["sft_sha256"]
    metadata["training"] = training
    metadata["splits"] = splits
    write_json(trial / "report.json", metadata)

    lines = [
        "# Эксперимент DPO", "",
        f"- Модель — `{metadata['base_model']}`, ревизия `{metadata['model_snapshot']}`.",
        f"- Исходный SFT-чекпоинт — `{metadata['sft_checkpoint']}`. Попытка №{int(trial.name)}.",
        f"- Seed — {metadata['seed']}. Лимиты генерации — {metadata['max_context_tokens']} токенов "
        f"контекста и {metadata['max_new_tokens']} новых токенов.",
        f"- Обучение — β={training['beta']}, learning rate={training['learning_rate']}, "
        f"{training['epochs']} эпох, выбрана эпоха {training['selected_epoch']}.",
        f"- DPO loss на valid — {training['reference_valid_loss']:.4f} → {training['selected_valid_loss']:.4f}.",
        f"- Доля пар valid с ростом относительного предпочтения — {training['selected_valid_accuracy']:.1%} "
        "(половина балла за равенство).",
        f"- Пиковая память MLX — {training['peak_memory_gib']:.2f} ГиБ. Время — {training['seconds']:.1f} с.",
        "", "## Пары предпочтений", "",
        "| Набор | Сгенерировано | Выбрано A или B | Ничья | Оба плохие | Ждут разметки |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for split in ("train", "valid"):
        counts = splits[split]
        votes = counts["votes"]["preference"]
        lines.append(
            f"| {split} | {counts['generated']} | {votes['A'] + votes['B']} | "
            f"{votes['tie']} | {votes['both_bad']} | {votes['pending']} |"
        )
    lines.extend(["", "## Слепой тест SFT против DPO", ""])
    if "test" not in splits:
        lines.append("Тестовые пары ещё не подготовлены.")
    else:
        counts = splits["test"]
        if any(votes["pending"] for votes in counts["votes"].values()):
            lines.extend(["Разметка пока неполная.", ""])
        lines.extend([
            f"Пар — {counts['generated']}. Совпавшие непустые ответы — {counts['identical_nonempty']}. "
            f"Обе генерации пустые — {counts['both_empty']}.", "",
            "| Критерий | Победа DPO | Победа SFT | Ничья | Оба плохие | Ждут разметки | Доля побед DPO среди решённых |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for question, label in (("relevance", "Уместность"), ("style", "Сходство стиля")):
            votes = counts["votes"][question]
            decisive = votes["dpo"] + votes["sft"]
            rate = f"{votes['dpo'] / decisive:.1%}" if decisive else "—"
            lines.append(
                f"| {label} | {votes['dpo']} | {votes['sft']} | {votes['tie']} | "
                f"{votes['both_bad']} | {votes['pending']} | {rate} |"
            )
    (trial / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Отчёт: {trial / 'report.md'}")


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("Нужно положительное целое число.")
    return value


def positive_float(text: str) -> float:
    import math

    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Нужно положительное конечное число.")
    return value


def seed_int(text: str) -> int:
    value = int(text)
    if not 0 <= value < 2**31:
        raise argparse.ArgumentTypeError("Seed должен быть от 0 до 2147483647.")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Сгенерировать пары train и valid")
    prep.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    prep.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    prep.add_argument("--train-pairs", type=positive_int, default=120)
    prep.add_argument("--valid-pairs", type=positive_int, default=30)
    prep.add_argument("--max-context-tokens", type=positive_int, default=768)
    prep.add_argument("--max-new-tokens", type=positive_int, default=64)
    prep.add_argument("--seed", type=seed_int, default=42)
    labels = commands.add_parser("label", help="Разметить пары вслепую")
    labels.add_argument("split", choices=("train", "valid", "test"))
    labels.add_argument("--trial", type=positive_int)
    trainer = commands.add_parser("train", help="Обучить DPO поверх исходного SFT-адаптера")
    trainer.add_argument("--epochs", type=positive_int, default=2)
    trainer.add_argument("--learning-rate", type=positive_float, default=1e-5)
    trainer.add_argument("--beta", type=positive_float, default=0.1)
    test = commands.add_parser("prepare-test", help="Сгенерировать слепое A/B для SFT и DPO")
    test.add_argument("--pairs", type=positive_int, default=120)
    test.add_argument("--trial", type=positive_int)
    summary = commands.add_parser("report", help="Собрать агрегированный отчёт")
    summary.add_argument("--trial", type=positive_int)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)

    try:
        with (args.run / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "prepare":
                prepare(args)
            elif args.command == "train":
                from dpo_train import train

                train(args)
            elif args.command == "label" and args.split != "test":
                label_stage(stage_path(args.run, args.split), args.split)
            else:
                trial = choose_trial(args.run, args.trial)
                if args.command == "prepare-test":
                    manifest = read_json(args.run / "manifest.json")
                    training = read_json(trial / "training.json")
                    if sha256(trial / "adapter" / "adapters.safetensors") != training["selected_adapter_sha256"]:
                        raise ValueError("Сохранённый DPO-адаптер изменился после обучения.")
                    model, tokenizer = load_sft(manifest)
                    collect(args.run, manifest, "test", args.pairs, model, tokenizer, trial)
                elif args.command == "label":
                    label_stage(stage_path(args.run, "test", trial), "test")
                report(args.run, trial)
    except BlockingIOError:
        parser.exit(1, "Этот запуск уже открыт другой командой.\n")
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
