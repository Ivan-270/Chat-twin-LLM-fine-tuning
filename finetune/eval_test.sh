#!/usr/bin/env bash
# Сравнение базовой модели и адаптеров на общем наборе DATA.
set -euo pipefail

MODEL="${MODEL:-mlx-community/Qwen3-4B-Instruct-2507-4bit}"
DATA="${DATA:-data/processed_v2}"
BATCHES="${BATCHES:-100}"

run() {  # Пустой путь адаптера выбирает базовую модель.
  local out
  out=$(mlx_lm.lora --model "$MODEL" --data "$DATA" --test --test-batches "$BATCHES" \
        --adapter-path "$2" 2>&1) || { echo "$1: ОШИБКА"; echo "$out" | tail -5; return; }
  printf "%-10s %s\n" "$1" "$(echo "$out" | grep 'Test loss')"
}

echo "test: $DATA ($BATCHES батчей)"
run base ""
for dir in adapters/eval/*/; do
  run "$(basename "$dir")" "$dir"
done
