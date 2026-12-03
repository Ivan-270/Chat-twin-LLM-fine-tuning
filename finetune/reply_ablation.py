"""Контролируемое сравнение способов построить контекст Telegram Reply."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import random
import subprocess
from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from dpo import (
    GENERATION, adapter_signature, candidate_generator, positive_int, prompt_tokens, read_json, seed_int,
    sha256, write_json,
)
from reply_ablation_data import MAX_SEQUENCE, POLICIES, SPLITS, prepare_data


ROOT = Path(__file__).resolve().parents[1]
MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
BATCH_SIZE = 4
DEFAULT_OUT = ROOT / "data/reply-ablation"
QUESTIONS = {
    "relevance": "Какой ответ лучше продолжает разговор?",
    "style": "Какой ответ ближе к манере автора?",
}


def prepare(args) -> None:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer

    if (args.out / "manifest.json").exists():
        raise ValueError("Датасет уже подготовлен. Для другой конфигурации укажите новый --out.")
    if any((args.out / name).exists() for name in (*POLICIES, "meta")):
        raise ValueError("В каталоге есть результаты незавершённой подготовки. Укажите новый --out.")
    counts = {"train": args.train_examples, "valid": args.valid_examples, "test": args.test_examples}
    if counts["train"] % BATCH_SIZE or counts["valid"] < BATCH_SIZE:
        raise ValueError("Размер train должен быть кратен четырём, а valid содержать хотя бы четыре примера.")
    export_hash = sha256(args.export)
    try:
        model_path = snapshot_download(MODEL, local_files_only=True)
    except LocalEntryNotFoundError:
        model_path = snapshot_download(MODEL, allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    summary = prepare_data(args.export, args.bot, args.out, tokenizer, counts, args.seed)
    write_json(args.out / "manifest.json", {
        "model": MODEL, "model_path": model_path, "model_snapshot": Path(model_path).name,
        "source_sha256": export_hash, "seed": args.seed, "splits": summary, "max_seq_length": MAX_SEQUENCE,
        "dataset_sha256": {
            split: {policy: sha256(args.out / policy / f"{split}.jsonl") for policy in (*POLICIES, "meta")}
            for split in SPLITS
        },
        "packages": {name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    })


def train(args) -> None:
    import yaml

    if len(set(args.policies)) != 2:
        raise ValueError("Выберите два разных способа построения контекста.")
    manifest = read_json(args.out / "manifest.json")
    trainer = ROOT / ".venv/bin/mlx_lm.lora"
    if not trainer.is_file():
        raise ValueError("Не найден .venv/bin/mlx_lm.lora.")
    for policy in args.policies:
        for split in ("train", "valid"):
            if sha256(args.out / policy / f"{split}.jsonl") != manifest["dataset_sha256"][split][policy]:
                raise ValueError(f"Подготовленный набор {policy}/{split} изменился.")
    config = yaml.safe_load((ROOT / "finetune/lora_qwen3_4b_v2.yaml").read_text(encoding="utf-8"))
    steps = manifest["splits"]["train"]["examples"] // BATCH_SIZE
    warmup = min(50, steps // 10)
    config["lr_schedule"]["warmup"] = warmup
    config["lr_schedule"]["arguments"][1] = max(1, steps - warmup)
    config.update(model=manifest["model_path"], iters=steps, seed=manifest["seed"],
                  batch_size=BATCH_SIZE, grad_accumulation_steps=1, train=True, test=False,
                  max_seq_length=MAX_SEQUENCE)
    for policy in args.policies:
        directory = args.out / "models" / policy
        completion = directory / "completed.json"
        if completion.exists():
            if read_json(completion)["adapter_sha256"] != adapter_signature(directory):
                raise ValueError(f"Веса {policy} изменились после обучения.")
            continue
        if directory.exists():
            raise ValueError(f"В {directory} осталась незавершённая попытка. Сохраните её под другим именем.")
        directory.mkdir(parents=True)
        config_path = directory / "train_config.json"
        write_json(config_path, {**config, "data": str(args.out / policy), "adapter_path": str(directory)})
        print(f"{policy}: {steps} шагов. Лог {directory / 'train.log'}", flush=True)
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        with (directory / "train.log").open("w", encoding="utf-8") as log, subprocess.Popen(
            [str(trainer), "--config", str(config_path)], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait():
                raise ValueError(f"Обучение {policy} прервалось. Подробности в train.log.")
        write_json(completion, {"steps": steps, "adapter_sha256": adapter_signature(directory)})


def evaluation_inputs(out: Path, split: str, count: int) -> list[tuple[dict, dict]]:
    examples = []
    with ExitStack() as stack:
        streams = [
            stack.enter_context((out / policy / f"{split}.jsonl").open(encoding="utf-8"))
            for policy in ("meta", *POLICIES)
        ]
        for meta, *variants in zip(*streams, strict=True):
            rows = {policy: json.loads(line)["messages"] for policy, line in zip(POLICIES, variants)}
            if any(row[-1] != rows["reply"][-1] for row in rows.values()):
                raise ValueError("У условий различаются целевые ответы.")
            examples.append((json.loads(meta), rows))
            if len(examples) == count:
                return examples
    raise ValueError(f"В {split} доступно только {len(examples)} примеров. Уменьшите --n.")


def conditions(out: Path, args) -> dict:
    if args.phase == "screen":
        return {policy: {"context": policy, "adapter": None} for policy in POLICIES}
    policies = args.policies
    if policies is None or len(set(policies)) != 2:
        raise ValueError("Для trained укажите те же два разных --policies, что при обучении.")
    result = {}
    for policy in policies:
        adapter = out / "models" / policy
        completion = read_json(adapter / "completed.json")
        if completion["adapter_sha256"] != adapter_signature(adapter):
            raise ValueError(f"Веса {policy} изменились после обучения.")
        for context in policies:
            result[f"{policy}/{context}"] = {
                "context": context, "adapter": str(adapter), "adapter_sha256": completion["adapter_sha256"],
            }
    return result


def stage_file(out: Path, phase: str) -> Path:
    return out / f"private-{phase}.json"


def evaluate(args) -> None:
    manifest = read_json(args.out / "manifest.json")
    phase = args.phase
    split = "valid" if phase == "screen" else "test"
    designs = conditions(args.out, args)
    settings = {
        "phase": phase, "split": split, "n": args.n, "seed": manifest["seed"],
        "model": manifest["model"], "model_snapshot": manifest["model_snapshot"],
        "conditions": designs, "generation": GENERATION, "max_new_tokens": 64,
        "inputs_sha256": {
            policy: sha256(args.out / policy / f"{split}.jsonl") for policy in ("meta", *POLICIES)
        },
    }
    if settings["inputs_sha256"] != manifest["dataset_sha256"][split]:
        raise ValueError(f"Подготовленный набор {split} изменился.")
    examples = evaluation_inputs(args.out, split, args.n)
    evaluate_conditions(args.out, manifest["model_path"], settings, examples)


def evaluate_conditions(out: Path, model_path: str, settings: dict, examples: list[tuple[dict, dict]]) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from dpo_train import sequence_logp

    phase = settings["phase"]
    designs = settings["conditions"]
    has_reference = settings.get("has_reference", True)
    file = stage_file(out, phase)
    if file.exists():
        state = read_json(file)
        if state["settings"] != settings:
            raise ValueError("Условия оценки изменились. Используйте другой --out для новой попытки.")
    else:
        state = {"settings": settings, "complete": False, "rows": [
            {**meta, "outputs": {}, "votes": {}} for meta, _ in examples
        ]}
        write_json(file, state)

    for adapter in dict.fromkeys(design["adapter"] for design in designs.values()):
        selected = {
            name: design["context"] for name, design in designs.items() if design["adapter"] == adapter
        }
        if all(name in row["outputs"] for name in selected for row in state["rows"]):
            continue
        model, tokenizer = load(model_path, adapter_path=adapter)
        sample = candidate_generator(model, tokenizer, settings)
        for index, ((_, inputs), row) in enumerate(zip(examples, state["rows"], strict=True), 1):
            if has_reference:
                target = tokenizer.encode(next(iter(inputs.values()))[-1]["content"], add_special_tokens=False)
                target.append(tokenizer.eos_token_id)
            for name, policy in selected.items():
                if name in row["outputs"]:
                    continue
                messages = inputs[policy][:-1] if has_reference else inputs[policy]
                prefix = prompt_tokens(tokenizer, messages)
                started = monotonic()
                reply = sample(prefix, settings["seed"] + index)
                seconds = monotonic() - started
                result = {"answer": reply, "context_tokens": len(prefix), "seconds": seconds}
                if has_reference:
                    nll = -sequence_logp(model, mx.array(prefix + target), len(prefix)).item()
                    if not math.isfinite(nll):
                        raise ValueError("Получен неконечный loss.")
                    result.update(nll=nll, target_tokens=len(target))
                row["outputs"][name] = result
                write_json(file, state)
            if index % 10 == 0 or index == len(examples):
                print(f"{phase} {adapter or 'base'}: {index}/{len(examples)}", flush=True)
        del sample, model, tokenizer
        mx.clear_cache()
    state["complete"] = True
    write_json(file, state)
    report(out, phase, state)


def label(out: Path, phase: str, limit: int | None = None) -> None:
    path = stage_file(out, phase)
    state = read_json(path)
    if not state["complete"]:
        raise ValueError("Сначала завершите evaluate.")
    names = sorted(state["settings"]["conditions"])
    rows = state["rows"][:limit]
    for index, row in enumerate(rows, 1):
        pending = [criterion for criterion in QUESTIONS if criterion not in row["votes"]]
        if not pending:
            continue
        order = random.Random(state["settings"]["seed"] + 10_000 + index).sample(names, len(names))
        by_answer = {}
        for name in order:
            by_answer.setdefault(row["outputs"][name]["answer"], []).append(name)
        choices = dict(zip("abcdef", by_answer))
        if len(choices) == 1:
            row["votes"].update(dict.fromkeys(pending, "tie" if next(iter(choices.values())) else "both_bad"))
            write_json(path, state)
            continue
        print(f"\n[{index}/{len(rows)}]")
        review = row["review_context"][1:]
        if review:
            print("Общая история")
            for message in review:
                print(f"{message['role']}> {message['content']}")
        print(f"\nЯкорь\n{row['anchor']}")
        for key, answer in choices.items():
            print(f"\n{key.upper()}\n{answer or '[пустой ответ]'}")
        for criterion in pending:
            print(QUESTIONS[criterion])
            while True:
                try:
                    choice = input(f"{'/'.join(choices)} — выбор, t — ничья, x — все плохие, q — выход: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    print()
                    choice = "q"
                if choice == "q":
                    report(out, phase, state)
                    return
                vote = by_answer[choices[choice]] if choice in choices else {"t": "tie", "x": "both_bad"}.get(choice)
                if vote:
                    row["votes"][criterion] = vote
                    write_json(path, state)
                    break
    report(out, phase, state)


def paired_loss_delta(rows: list[dict], name: str, baseline: str) -> dict:
    totals = {}
    for row in rows:
        candidate, reference = (row["outputs"][key] for key in (name, baseline))
        difference, tokens = totals.get(row["session"], (0.0, 0))
        totals[row["session"]] = difference + candidate["nll"] - reference["nll"], tokens + candidate["target_tokens"]
    sessions = list(totals.values())
    delta = math.fsum(diff for diff, _ in sessions) / sum(tokens for _, tokens in sessions)
    interval = None
    if len(sessions) > 1:
        rng = random.Random(42)
        draws = []
        for _ in range(2000):
            sampled = rng.choices(sessions, k=len(sessions))
            draws.append(math.fsum(diff for diff, _ in sampled) / sum(tokens for _, tokens in sampled))
        draws.sort()
        interval = [draws[49], draws[1949]]
    return {"delta": delta, "session_bootstrap_ci95": interval}


def report(out: Path, phase: str, state: dict) -> None:
    if not state["complete"]:
        raise ValueError("Оценка ещё не завершена.")
    settings = state["settings"]
    rows = state["rows"]
    names = list(settings["conditions"])
    baseline = "reply" if "reply" in names else names[0]
    has_reference = settings.get("has_reference", True)
    groups = {"all": rows}
    if rows and "reply_depth" in rows[0]:
        groups.update(
            depth_0_1=[row for row in rows if row["reply_depth"] <= 1],
            depth_2_plus=[row for row in rows if row["reply_depth"] >= 2],
        )
    result = {}
    title = settings.get("title", f"Reply ablation — {phase}")
    lines = [
        f"# {title}", "", f"Набор — `{settings['split']}`. Сид — {settings['seed']}.", "",
        "Совпавшие варианты показываются один раз. Если такой вариант побеждает, голос получают все его условия.", "",
    ]
    if has_reference:
        lines.extend([f"Δ NLL считается относительно `{baseline}`. Интервалы 95% получены бутстрэпом по сессиям.", ""])
    for note in settings.get("notes", ()):
        lines.extend([note, ""])
    for group, examples in groups.items():
        if not examples:
            continue
        scores = {}
        counts = {criterion: Counter() for criterion in QUESTIONS}
        for criterion, tally in counts.items():
            for row in examples:
                vote = row["votes"].get(criterion, "pending")
                tally.update(vote if isinstance(vote, list) else [vote])
        sessions = len({row["session"] for row in examples})
        lines.extend([
            f"## {group} ({len(examples)} примеров, {sessions} {settings.get('group_unit', 'сессий')})", "",
            "| Условие | " + ("NLL ответа ↓ | Δ NLL [95% ДИ] | " if has_reference else "")
            + "Входных токенов, среднее | Генерация, с/ответ | Уместность, победы | Стиль, победы |",
            "|---|" + ("---:|---:|" if has_reference else "") + "---:|---:|---:|---:|",
        ])
        for name in names:
            outputs = [row["outputs"][name] for row in examples]
            metrics = {
                "mean_context_tokens": math.fsum(item["context_tokens"] for item in outputs) / len(outputs),
                "mean_generation_seconds": math.fsum(item["seconds"] for item in outputs) / len(outputs),
            }
            loss_columns = ""
            if has_reference:
                metrics["nll"] = math.fsum(item["nll"] for item in outputs) / sum(item["target_tokens"] for item in outputs)
                comparison = "—"
                if name != baseline:
                    metrics.update(paired_loss_delta(examples, name, baseline))
                    comparison = f"{metrics['delta']:+.4f}"
                    if interval := metrics["session_bootstrap_ci95"]:
                        comparison += f" [{interval[0]:+.4f}, {interval[1]:+.4f}]"
                loss_columns = f"{metrics['nll']:.4f} | {comparison} | "
            scores[name] = metrics
            lines.append(
                f"| {name} | {loss_columns}{metrics['mean_context_tokens']:.1f} | "
                f"{metrics['mean_generation_seconds']:.2f} | {counts['relevance'].get(name, 0)} | "
                f"{counts['style'].get(name, 0)} |"
            )
        lines.append("")
        for criterion, tally in counts.items():
            lines.append(
                f"- {criterion} — ничьих {tally.get('tie', 0)}, все плохие {tally.get('both_bad', 0)}, "
                f"ждут оценки {tally.get('pending', 0)}."
            )
        lines.append("")
        result[group] = {"examples": len(examples), "sessions": sessions, "scores": scores, "votes": counts}
    contrasts = {}
    if settings.get("contrasts"):
        lines.extend(["## Парные сравнения на всём тесте", "",
                      "| Условие | Контроль | Δ NLL | 95% ДИ |", "|---|---|---:|---|"])
        for candidate, control in settings["contrasts"]:
            comparison = paired_loss_delta(rows, candidate, control)
            interval = comparison["session_bootstrap_ci95"]
            rendered = f"[{interval[0]:+.4f}, {interval[1]:+.4f}]" if interval else "—"
            lines.append(f"| {candidate} | {control} | {comparison['delta']:+.4f} | {rendered} |")
            contrasts[f"{candidate} - {control}"] = comparison
        lines.append("")
    aggregate = {"settings": settings, "reference_condition": baseline, "groups": result}
    if contrasts:
        aggregate["contrasts"] = contrasts
    write_json(out / f"report-{phase}.json", aggregate)
    (out / f"report-{phase}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Отчёт — {out / f'report-{phase}.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--export", type=Path, default=ROOT / "data/raw/result_v2.json")
    prep.add_argument("--bot", default="me")
    prep.add_argument("--train-examples", type=positive_int, default=2000)
    prep.add_argument("--valid-examples", type=positive_int, default=400)
    prep.add_argument("--test-examples", type=positive_int, default=400)
    prep.add_argument("--seed", type=seed_int, default=42)
    training = commands.add_parser("train")
    training.add_argument("policies", nargs=2, choices=POLICIES)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("phase", choices=("screen", "trained"))
    evaluation.add_argument("--n", type=positive_int, default=120)
    evaluation.add_argument("--policies", nargs=2, choices=POLICIES)
    labeling = commands.add_parser("label")
    labeling.add_argument("phase", choices=("screen", "trained"))
    labeling.add_argument("--limit", type=positive_int, help="Оценить только первые N примеров из выборки.")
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
            else:
                label(args.out, args.phase, args.limit)
    except BlockingIOError:
        parser.exit(1, "Эксперимент уже открыт другой командой.\n")
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
