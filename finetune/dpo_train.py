"""DPO на исходных LoRA-параметрах Qwen3, с замороженным референсом."""

from __future__ import annotations

import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx import optimizers
from mlx.utils import tree_flatten
from mlx_lm.tuner.trainer import grad_checkpoint

from dpo import load_sft, prompt_tokens, read_json, report, sha256, stage_path, write_json


@dataclass
class Preference:
    chosen: mx.array
    rejected: mx.array
    prompt_length: int
    reference_margin: float = 0.0


def sequence_logp(model, tokens: mx.array, prompt_length: int) -> mx.array:
    # Проецируем на словарь только позиции, предсказывающие ответ, включая EOS.
    hidden = model.model(tokens[None, :-1])[:, prompt_length - 1:]
    logits = model.model.embed_tokens.as_linear(hidden) if model.args.tie_word_embeddings else model.lm_head(hidden)
    targets = tokens[None, prompt_length:]
    return -nn.losses.cross_entropy(logits.astype(mx.float32), targets, reduction="sum")


def policy_margin(model, pair: Preference) -> mx.array:
    return sequence_logp(model, pair.chosen, pair.prompt_length) - sequence_logp(
        model, pair.rejected, pair.prompt_length,
    )


def dpo_loss(margin: mx.array, reference_margin: float, beta: float) -> mx.array:
    return mx.logaddexp(mx.array(0.0), -beta * (margin - reference_margin))


def labeled_preferences(path: Path) -> list[dict]:
    state = read_json(path)
    pairs = [row for row in state["rows"] if row["status"] == "pair"]
    if not state["complete"] or any("preference" not in row["votes"] for row in pairs):
        raise ValueError(f"Завершите подготовку и разметку набора {state['split']}.")
    selected = [row for row in pairs if row["votes"]["preference"] in ("A", "B")]
    if not selected:
        raise ValueError(f"В {state['split']} нужна хотя бы одна пара с выбором A или B.")
    return selected


def encode_preference(tokenizer, row: dict) -> Preference:
    prompt = prompt_tokens(tokenizer, row["context"])
    eos = tokenizer.eos_token_id
    sequences = []
    for answer in row["answers"]:
        continuation = tokenizer.encode(answer, add_special_tokens=False)
        sequences.append(mx.array(prompt + continuation + [eos]))
    winner = "AB".index(row["votes"]["preference"])
    return Preference(sequences[winner], sequences[1 - winner], len(prompt))


def evaluate(model, pairs: list[Preference], beta: float) -> tuple[float, float]:
    losses, wins = [], 0.0
    for pair in pairs:
        margin = policy_margin(model, pair)
        loss = dpo_loss(margin, pair.reference_margin, beta)
        mx.eval(margin, loss)
        losses.append(loss.item())
        delta = margin.item() - pair.reference_margin
        wins += 1.0 if delta > 0 else 0.5 if delta == 0 else 0.0
    return math.fsum(losses) / len(pairs), wins / len(pairs)


def save_weights(model, destination: Path) -> None:
    temporary = destination.with_name("weights.tmp.safetensors")
    mx.save_safetensors(str(temporary), dict(tree_flatten(model.trainable_parameters())))
    temporary.replace(destination)


def train(args) -> None:
    run = args.run
    manifest = read_json(run / "manifest.json")
    paths = {split: stage_path(run, split) for split in ("train", "valid")}
    selected = {split: labeled_preferences(path) for split, path in paths.items()}
    if {row["id"] for row in selected["train"]} & {row["id"] for row in selected["valid"]}:
        raise ValueError("Контексты train и valid пересекаются.")
    settings = {
        "epochs": args.epochs, "learning_rate": args.learning_rate, "beta": args.beta,
        "optimizer": "AdamW", "batch_size": 1, "weight_decay": 0.0, "max_grad_norm": 1.0,
        "seed": manifest["seed"], "gradient_checkpointing": True, "dropout_during_dpo": False,
        "train_pairs": len(selected["train"]), "valid_pairs": len(selected["valid"]),
        "label_sha256": {split: sha256(path) for split, path in paths.items()},
    }
    model, tokenizer = load_sft(manifest)
    if model.model_type != "qwen3":
        raise ValueError("Этот тренер поддерживает Qwen3 с LoRA-адаптером.")
    adapter_config = read_json(Path(manifest["sft_adapter"]) / "adapter_config.json")
    if adapter_config.get("fine_tune_type", "lora") != "lora":
        raise ValueError("Исходный адаптер должен использовать LoRA.")
    model.freeze()
    model.unfreeze(keys=["lora_a", "lora_b"])
    model.eval()  # Сохраняем градиенты LoRA, но отключаем dropout для сравнения с референсом.
    params = dict(tree_flatten(model.trainable_parameters()))
    reference_names = set(mx.load(str(Path(manifest["sft_adapter"]) / "adapters.safetensors")))
    if not params or set(params) != reference_names:
        raise ValueError("Обучаемые параметры не совпали с весами исходного адаптера.")
    settings["trainable_parameters"] = sum(parameter.size for parameter in params.values())
    batches = {split: [encode_preference(tokenizer, row) for row in rows] for split, rows in selected.items()}

    parent = run / "trials"
    parent.mkdir(exist_ok=True)
    index = max((int(path.name) for path in parent.iterdir() if path.is_dir() and path.name.isdecimal()), default=0)
    trial = parent / f"{index + 1:03d}"
    adapter = trial / "adapter"
    adapter.mkdir(parents=True)
    write_json(trial / "settings.json", settings)
    write_json(adapter / "adapter_config.json", {
        **{key: adapter_config[key] for key in ("model", "num_layers", "lora_parameters")},
        "fine_tune_type": "lora",
    })
    print(f"Попытка {trial.name}. Результаты: {trial}", flush=True)
    mx.random.seed(manifest["seed"])
    mx.reset_peak_memory()
    started = time.perf_counter()
    for split, pairs in batches.items():
        for index, pair in enumerate(pairs, 1):
            pair.reference_margin = policy_margin(model, pair).item()
            if not math.isfinite(pair.reference_margin):
                raise ValueError("Неконечный log-probability референса.")
            if index % 10 == 0 or index == len(pairs):
                print(f"Референс {split}: {index}/{len(pairs)}", flush=True)
                mx.clear_cache()

    grad_checkpoint(model.layers[0])
    optimizer = optimizers.AdamW(learning_rate=args.learning_rate, weight_decay=0.0)

    def loss_fn(policy, pair):
        return dpo_loss(policy_margin(policy, pair), pair.reference_margin, args.beta)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = random.Random(manifest["seed"])
    best_loss = math.inf
    best_epoch = 0
    step = 0
    with (trial / "training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "step", "phase", "loss", "preference_accuracy", "elapsed_seconds"])
        writer.writerow([0, 0, "valid", math.log(2), 0.5, time.perf_counter() - started])
        file.flush()
        for epoch in range(1, args.epochs + 1):
            train_pairs = rng.sample(batches["train"], len(batches["train"]))
            for pair in train_pairs:
                loss, grads = loss_and_grad(model, pair)
                grads, norm = optimizers.clip_grad_norm(grads, settings["max_grad_norm"])
                mx.eval(loss, norm)
                if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
                    raise ValueError("Появились неконечные значения при обучении.")
                optimizer.update(model, grads)
                mx.eval(model.trainable_parameters(), optimizer.state)
                step += 1
                writer.writerow([epoch, step, "train", loss.item(), "", time.perf_counter() - started])
                file.flush()
                if step % 10 == 0:
                    print(f"Шаг {step}: loss {loss.item():.4f}", flush=True)
                    mx.clear_cache()
            valid_loss, accuracy = evaluate(model, batches["valid"], args.beta)
            if not math.isfinite(valid_loss):
                raise ValueError("Неконечный loss на valid.")
            writer.writerow([epoch, step, "valid", valid_loss, accuracy, time.perf_counter() - started])
            file.flush()
            print(f"Эпоха {epoch}: valid loss {valid_loss:.4f}, preference accuracy {accuracy:.1%}", flush=True)
            if valid_loss < best_loss:
                best_epoch, best_loss, best_accuracy = epoch, valid_loss, accuracy
                save_weights(model, adapter / "adapters.safetensors")

    write_json(trial / "training.json", {
        **settings, "optimizer_steps": step, "reference_valid_loss": math.log(2),
        "selected_epoch": best_epoch, "selected_valid_loss": best_loss, "selected_valid_accuracy": best_accuracy,
        "selected_adapter_sha256": sha256(adapter / "adapters.safetensors"),
        "seconds": time.perf_counter() - started, "peak_memory_gib": mx.get_peak_memory() / (1024 ** 3),
    })
    report(run, trial)
