"""Continue the Reply-only LoRA from its saved 500-step checkpoint."""

from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path


def main() -> int:
    project = Path(__file__).resolve().parents[1]
    source = Path("adapters/qwen3-4b-r16-reply-only")
    destination = Path("adapters/qwen3-4b-r16-reply-only-1000")
    trainer = project / ".venv/bin/mlx_lm.lora"
    start_step, end_step = 500, 1000
    checkpoint = source / f"{start_step:07d}_adapters.safetensors"
    if not trainer.is_file() or not os.access(trainer, os.X_OK):
        raise SystemExit("Не найден исполняемый .venv/bin/mlx_lm.lora.")
    if not (project / checkpoint).is_file():
        raise SystemExit(f"Не найден исходный чекпоинт {checkpoint}.")

    config_path = project / source / "adapter_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["iters"] != start_step or config["fine_tune_type"] != "lora":
        raise SystemExit(f"В {config_path} ожидалась конфигурация LoRA на {start_step} шагов.")
    dataset = Path(config["data"])
    for split in ("train", "valid", "test"):
        if not (project / dataset / f"{split}.jsonl").is_file():
            raise SystemExit(f"Не найден {dataset / f'{split}.jsonl'}.")

    original = config["lr_schedule"]
    if original["name"] != "cosine_decay":
        raise SystemExit("В исходном запуске ожидалось косинусное расписание learning rate.")
    peak_lr, decay_steps, floor_lr = original["arguments"]
    warmup = original.get("warmup", 0)
    # MLX joins the decay schedule at warmup + 1 when warmup is enabled.
    decay_start = warmup + 1 if warmup else 0
    completed_decay = min(start_step - decay_start, decay_steps)
    if completed_decay < 0:
        raise SystemExit("На исходном чекпоинте warmup ещё не завершился.")
    decay_fraction = (1 + math.cos(math.pi * completed_decay / decay_steps)) / 2
    start_lr = floor_lr + (peak_lr - floor_lr) * decay_fraction
    remaining = end_step - start_step
    config.pop("config", None)
    config.update(
        adapter_path=str(destination),
        resume_adapter_file=str(checkpoint),
        iters=remaining,
        seed=config["seed"] + 1,
        learning_rate=start_lr,
        lr_schedule={"name": "cosine_decay", "arguments": [start_lr, remaining, floor_lr]},
        report_to=None,
    )

    try:
        (project / destination).mkdir()
    except FileExistsError:
        raise SystemExit(f"Каталог {destination} уже существует. Результаты в нём сохранены.") from None

    run_config = destination / "resume_config.json"
    (project / run_config).write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log_path = destination / "train.log"
    print(f"Шаги {start_step + 1}–{end_step}. Лог: {log_path}", flush=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.setdefault("HF_HUB_OFFLINE", "1")
    with (project / log_path).open("w", encoding="utf-8") as log, subprocess.Popen(
        [str(trainer), "--config", str(run_config)],
        cwd=project,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as process:
        print(
            f"Начальные веса: {checkpoint}. Локальные шаги 1–{remaining} соответствуют {start_step + 1}–{end_step}.",
            file=log,
            flush=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
