"""Shared long-answer mechanics for text replay and TRAIN slow-mode selection."""
import re
from statistics import mean

from steering_lite.calibrate import _ngram_rep

SUFFIX = " Give a detailed answer of roughly 500 words, with reasoning and examples."
ROLE_LEAK = re.compile(r"<\s*/?\s*think\s*>|^\s*(user|assistant|system)\s*$", re.I | re.M)
GRID = tuple(2.0 ** (n / 6) for n in range(-30, 85))
BREAK_GRID = GRID[12::4]
REPETITION_THRESHOLD = 0.5
REPEAT_OR_ROLE_RATE = 0.25
EMPTY_RATE = 0.5


def worst_repetition(token_ids: list[int], window: int = 128) -> float:
    if len(token_ids) <= window:
        return _ngram_rep(token_ids)
    return max(
        _ngram_rep(token_ids[start : start + window])
        for start in range(0, len(token_ids) - window + 1, window // 4)
    )


def long_reply(reply_ids: list[int], text: str, limit: int) -> dict:
    return dict(reply_ids=reply_ids, text=text, reached_limit=len(reply_ids) == limit,
                repeated=worst_repetition(reply_ids) > REPETITION_THRESHOLD,
                role_leak=bool(ROLE_LEAK.search(text)))


def broken(records: list[dict]) -> bool:
    """Use the union of looping and role leaks; hitting the cap alone is not failure."""
    return (mean(r["repeated"] or r["role_leak"] for r in records) >= REPEAT_OR_ROLE_RATE
            or mean(not r["text"].strip() for r in records) >= EMPTY_RATE)
