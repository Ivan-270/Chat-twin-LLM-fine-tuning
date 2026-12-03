"""Сравнение Qwen и Reply-LoRA с BM25 и случайными примерами из истории."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from dpo import GENERATION, adapter_signature, positive_int, read_json, seed_int, sha256
from reply_ablation import ROOT, evaluate_conditions, label


WORDS = re.compile(r"[^\W_]+")
EXAMPLES = 2
SIDE_TOKENS = 48
K1, B = 1.2, 0.75
MODES = ("none", "random", "bm25")


def terms(text: str) -> list[str]:
    return WORDS.findall(text.casefold().replace("ё", "е"))


@dataclass(frozen=True)
class Example:
    id: int
    words: tuple[str, ...]
    demonstration: str
    tokens: int


class BM25:
    def __init__(self, examples: list[Example]):
        self.examples = examples
        self.postings = defaultdict(list)
        mean_length = sum(len(example.words) for example in examples) / len(examples)
        for index, example in enumerate(examples):
            norm = K1 * (1 - B + B * len(example.words) / mean_length)
            for word, frequency in Counter(example.words).items():
                weight = frequency * (K1 + 1) / (frequency + norm)
                self.postings[word].append((index, weight))

    def rank(self, query: tuple[str, ...]) -> dict[int, float]:
        scores = defaultdict(float)
        for word in dict.fromkeys(query):
            postings = self.postings.get(word, ())
            weight = math.log1p((len(self.examples) - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, score in postings:
                scores[index] += weight * score
        return scores


def load_split(source: Path, manifest: dict, split: str) -> list[tuple[dict, list[dict]]]:
    paths = [source / policy / f"{split}.jsonl" for policy in ("meta", "reply")]
    for policy, path in zip(("meta", "reply"), paths):
        if sha256(path) != manifest["dataset_sha256"][split][policy]:
            raise ValueError(f"Подготовленный набор {policy}/{split} изменился.")
    with paths[0].open(encoding="utf-8") as meta, paths[1].open(encoding="utf-8") as reply:
        return [(json.loads(key), json.loads(row)["messages"]) for key, row in zip(meta, reply, strict=True)]


def example_index(rows: list[tuple[dict, list[dict]]], tokenizer) -> BM25:
    def shorten(text: str) -> str:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        return tokenizer.decode(tokens[:SIDE_TOKENS], skip_special_tokens=True).strip()

    examples = []
    seen = set()
    for meta, messages in rows:
        anchor, target = meta["anchor"], messages[-1]["content"]
        words = tuple(terms(anchor))
        key = words, tuple(terms(target))
        if not words or key in seen:
            continue
        seen.add(key)
        text = f"Собеседник: {shorten(anchor)}\nАвтор: {shorten(target)}"
        examples.append(Example(meta["id"], words, text, len(tokenizer.encode(text, add_special_tokens=False))))
    if len(examples) < 2 * EXAMPLES:
        raise ValueError("Слишком мало разных тренировочных примеров для BM25 и случайного контроля.")
    return BM25(examples)


def retrieve(index: BM25, text: str, seed: int) -> tuple[list[Example], list[Example], int]:
    query = tuple(terms(text))
    pool = [i for i, example in enumerate(index.examples) if example.words != query]
    if len(pool) < 2 * EXAMPLES:
        raise ValueError("После фильтра совпадающих якорей осталось слишком мало кандидатов.")
    scores = index.rank(query)
    top = sorted((i for i in pool if i in scores), key=lambda i: (-scores[i], i))[:EXAMPLES]
    hits = len(top)
    rng = random.Random(seed)
    if hits < EXAMPLES:
        top.extend(rng.sample([i for i in pool if i not in top], EXAMPLES - hits))

    available = [i for i in pool if i not in top]
    random_control = []
    for item in top:
        size = index.examples[item].tokens
        matched = [i for i in available if abs(index.examples[i].tokens - size) <= 8]
        if not matched:
            distance = min(abs(index.examples[i].tokens - size) for i in available)
            matched = [i for i in available if abs(index.examples[i].tokens - size) == distance]
        control = rng.choice(matched)
        random_control.append(control)
        available.remove(control)
    return [index.examples[i] for i in top], [index.examples[i] for i in random_control], hits


def add_examples(messages: list[dict], demonstrations: list[Example]) -> list[dict]:
    header = ("\n\nПримеры из прошлых разговоров. Учитывай их, если они помогают ответить "
              "на текущее сообщение или передать манеру автора.\n\n")
    text = header + "\n\n".join(example.demonstration for example in demonstrations)
    return [{**messages[0], "content": messages[0]["content"] + text}, *messages[1:]]


def evaluate(args) -> None:
    from transformers import AutoTokenizer

    source = args.source.resolve()
    manifest = read_json(source / "manifest.json")
    previous = read_json(source / "report-trained.json")["settings"]
    if (previous["split"] != "test"
            or previous["inputs_sha256"]["meta"] != manifest["dataset_sha256"]["test"]["meta"]):
        raise ValueError("Предыдущая оценка и текущий тест имеют разные метаданные.")
    train, test = (load_split(source, manifest, name) for name in ("train", "test"))
    used = previous["n"]
    if not 0 < used < len(test):
        raise ValueError("Размер предыдущего теста не оставляет корректного резерва.")
    used_sessions = {meta["session"] for meta, _ in test[:used]}
    fresh = [(meta, messages) for meta, messages in test[used:] if meta["session"] not in used_sessions]
    count = args.n if args.n is not None else len(fresh)
    if not 0 < count <= len(fresh):
        raise ValueError(f"Доступно {len(fresh)} примеров из новых сессий. Уменьшите --n.")

    adapter = source / "models" / "reply"
    signature = adapter_signature(adapter)
    if read_json(adapter / "completed.json")["adapter_sha256"] != signature:
        raise ValueError("Веса Reply-LoRA изменились после обучения.")

    tokenizer = AutoTokenizer.from_pretrained(manifest["model_path"], local_files_only=True)
    index = example_index(train, tokenizer)
    examples = []
    hits = 0
    for position, (meta, messages) in enumerate(fresh[:count], 1):
        found, random_examples, found_count = retrieve(index, meta["anchor"], args.seed + position)
        hits += found_count
        examples.append((
            {**meta, "retrieved_example_ids": [item.id for item in found],
             "random_example_ids": [item.id for item in random_examples], "bm25_hits": found_count},
            {"none": messages, "random": add_examples(messages, random_examples),
             "bm25": add_examples(messages, found)},
        ))
    designs = {
        f"{model}/{mode}": {"context": mode, "adapter": str(adapter) if model == "lora" else None}
        for model in ("base", "lora") for mode in MODES
    }
    settings = {
        "phase": "retrieval", "title": "LoRA и поиск по истории", "split": "test", "n": count, "seed": args.seed,
        "generation": GENERATION, "max_new_tokens": 64, "conditions": designs,
        "model": manifest["model"], "model_snapshot": manifest["model_snapshot"], "adapter_sha256": signature,
        "inputs_sha256": {split: {policy: manifest["dataset_sha256"][split][policy] for policy in ("meta", "reply")}
                          for split in ("train", "test")},
        "excluded_ablation_examples": used, "excluded_ablation_sessions": len(used_sessions),
        "test_sessions": len({meta["session"] for meta, _ in examples}),
        "index_examples": len(index.examples), "examples_per_prompt": EXAMPLES, "tokens_per_example_side": SIDE_TOKENS,
        "bm25_k1": K1, "bm25_b": B, "bm25_positive_hits": hits, "bm25_fallbacks": EXAMPLES * count - hits,
        "notes": [
            f"Индекс — {len(index.examples)} примеров из обучающего набора. "
            f"Тест — {count} примеров из {len({meta['session'] for meta, _ in examples})} новых сессий.",
            f"BM25 нашёл {hits} из {EXAMPLES * count} демонстраций по совпадениям слов. "
            "Остальные места заполнены случайными примерами.",
        ],
        "contrasts": [
            ["lora/none", "base/none"],
            ["base/bm25", "base/none"], ["base/bm25", "base/random"],
            ["lora/bm25", "lora/none"], ["lora/bm25", "lora/random"], ["lora/bm25", "base/bm25"],
        ],
    }
    print(f"Индекс: {len(index.examples)} примеров. Тест: {count} примеров из {settings['test_sessions']} сессий.",
          flush=True)
    evaluate_conditions(args.out, manifest["model_path"], settings, examples)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/reply-ablation")
    parser.add_argument("--out", type=Path, default=ROOT / "data/history-retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("--n", type=positive_int, help="Число тестовых контекстов. По умолчанию весь свежий резерв.")
    scoring.add_argument("--seed", type=seed_int, default=42)
    labeling = commands.add_parser("label")
    labeling.add_argument("--limit", type=positive_int, default=30)
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with (args.out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == "evaluate":
                evaluate(args)
            else:
                label(args.out, "retrieval", args.limit)
    except BlockingIOError:
        parser.exit(1, "Эксперимент уже открыт другой командой.\n")
    except (ValueError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
