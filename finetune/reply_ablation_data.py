"""Matched Telegram Reply examples for the context ablation."""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
from preprocessing.prepare_data import Msg, merge_into_turns, parse_message, split_sessions
from preprocessing.prepare_replies import SYSTEM_PROMPT, is_media_only


POLICIES = ("timeline", "reply", "hybrid")
SPLITS = ("train", "valid", "test")
MAX_SEQUENCE = 1536
MAX_HISTORY_CHARS = 2000
MAX_TARGET_CHARS = 500
SESSION_GAP = timedelta(minutes=90)
WINDOW_GAP = timedelta(minutes=60)
FOLLOWUP_GAP = timedelta(minutes=2)
WINDOW = 8
MAX_HOPS = 4


def order(message: Msg):
    return message.ts, message.id


def explicit_replies(session: list[Msg], bot: str, by_id: dict[int, Msg]):
    consumed = set()
    for index, message in enumerate(session):
        if message.author != bot or message.id in consumed:
            continue
        anchor = by_id.get(message.reply_to)
        if anchor is None or anchor.author == bot or order(anchor) >= order(message) or is_media_only(anchor):
            continue
        target = [message]
        for next_index in range(index + 1, len(session)):
            following = session[next_index]
            if (following.author != bot or following.ts - target[-1].ts > FOLLOWUP_GAP
                    or following.reply_to not in (None, anchor.id)):
                break
            target.append(following)
            consumed.add(following.id)
        if not all(is_media_only(part) for part in target):
            yield message.id, anchor, "\n".join(part.text for part in target)


def reply_chain(anchor: Msg, by_id: dict[int, Msg]) -> list[Msg]:
    chain = []
    end = anchor
    for _ in range(MAX_HOPS):
        previous = by_id.get(end.reply_to)
        if previous is None or order(previous) >= order(end):
            break
        chain.append(previous)
        end = previous
    return chain


def limit_history(history: list[Msg], anchor: Msg) -> list[Msg]:
    remaining = MAX_HISTORY_CHARS - len(anchor.text)
    context = [anchor]
    for message in reversed(sorted(history, key=order)):
        remaining -= len(message.text) + 1
        if remaining < 0:
            break
        context.append(message)
    return list(reversed(context))


def message_list(context: list[Msg], bot: str) -> list[dict]:
    turns = merge_into_turns(context)
    if turns[0].author == bot:
        turns.pop(0)
    return [{"role": "system", "content": SYSTEM_PROMPT}] + [
        {"role": "assistant" if turn.author == bot else "user", "content": turn.text}
        for turn in turns
    ]


def contexts(anchor: Msg, bot: str, messages: list[Msg], by_id: dict[int, Msg], positions: dict[int, int]):
    index = positions[anchor.id]
    recent = [m for m in messages[max(0, index - WINDOW):index] if anchor.ts - m.ts <= WINDOW_GAP]
    chain = reply_chain(anchor, by_id)
    combined = {message.id: message for message in recent + chain}
    histories = dict(zip(POLICIES, (recent, chain, list(combined.values()))))
    selected = {policy: limit_history(history, anchor) for policy, history in histories.items()}
    common = {message.id: message for history in selected.values() for message in history}
    return (
        {policy: message_list(history, bot) for policy, history in selected.items()},
        message_list(sorted(common.values(), key=order), bot),
        len(chain),
    )


def prepare_data(export: Path, bot: str, destination: Path, tokenizer, counts: dict[str, int], seed: int) -> dict:
    raw = json.loads(export.read_text(encoding="utf-8"))
    messages = [
        m for row in (raw["messages"] if isinstance(raw, dict) else raw)
        if (m := parse_message(row, keep_media=True, replacements={})) is not None
    ]
    messages.sort(key=order)
    if bot not in {m.author for m in messages}:
        raise ValueError("Целевой автор не найден в экспорте.")
    by_id = {message.id: message for message in messages}
    if len(by_id) != len(messages):
        raise ValueError("ID сообщений в экспорте должны быть уникальны.")
    positions = {message.id: index for index, message in enumerate(messages)}
    sessions = split_sessions(messages, SESSION_GAP)
    if len(sessions) < 3:
        raise ValueError("Для временного сплита нужны хотя бы три сессии.")
    test_start = min(len(sessions) - 1, max(2, int(len(sessions) * 0.95)))
    valid_start = min(test_start - 1, max(1, int(len(sessions) * 0.90)))
    blocks = (sessions[:valid_start], sessions[valid_start:test_start], sessions[test_start:])
    summaries = {}
    for policy in (*POLICIES, "meta"):
        (destination / policy).mkdir()
    for split_index, (split, block) in enumerate(zip(SPLITS, blocks)):
        candidates = [
            (session[0].id, reply_id, anchor, target)
            for session in block
            for reply_id, anchor, target in explicit_replies(session, bot, by_id)
            if order(anchor) >= order(block[0][0])
        ]
        random.Random(seed + split_index).shuffle(candidates)
        count = 0
        rejected = Counter()
        with ExitStack() as stack:
            files = {
                policy: stack.enter_context((destination / policy / f"{split}.jsonl").open("w", encoding="utf-8"))
                for policy in (*POLICIES, "meta")
            }
            seen_anchors = set()
            for session_id, reply_id, anchor, target in candidates:
                if split != "train" and anchor.id in seen_anchors:
                    continue
                if len(anchor.text) > MAX_HISTORY_CHARS or len(target) > MAX_TARGET_CHARS:
                    rejected["chars"] += 1
                    continue
                inputs, review, depth = contexts(anchor, bot, messages, by_id, positions)
                rows = {
                    policy: ctx + [{"role": "assistant", "content": target}] for policy, ctx in inputs.items()
                }
                if any(
                    len(tokenizer.apply_chat_template(row, tokenize=True, return_dict=False)) > MAX_SEQUENCE
                    for row in rows.values()
                ):
                    rejected["sequence"] += 1
                    continue
                for policy, row in rows.items():
                    files[policy].write(json.dumps({"messages": row}, ensure_ascii=False) + "\n")
                meta = {"id": reply_id, "session": session_id, "anchor": anchor.text, "reply_depth": depth,
                        "review_context": review}
                files["meta"].write(json.dumps(meta, ensure_ascii=False) + "\n")
                seen_anchors.add(anchor.id)
                count += 1
                if count == counts[split]:
                    break
        if count != counts[split]:
            raise ValueError(f"Для {split} найдено {count} из {counts[split]} нужных примеров. Уменьшите размер.")
        summaries[split] = {"examples": count, "eligible_before_limits": len(candidates), "rejected": dict(rejected),
                            "sessions_in_time_block": len(block)}
        print(f"{split}: {count} общих примеров", flush=True)
    return summaries
