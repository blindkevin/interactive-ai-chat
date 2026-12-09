"""Shared text helpers used by the chat UI and memory code."""

from __future__ import annotations

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


def strip_think(text: str) -> str:
    """Remove ``<think>...</think>`` reasoning from a model reply.

    A partial block at the end is dropped too, so streaming does not show the
    raw ``<think>`` tag while a reasoning model is still thinking.
    """
    value = text or ""
    lowered = value.lower()
    kept: list[str] = []
    position = 0
    while True:
        start = lowered.find(_THINK_OPEN, position)
        if start < 0:
            tail = value[position:]
            tail_lower = tail.lower()
            # Hide a half-arrived "<think>" tag during streaming.
            for length in range(len(_THINK_OPEN) - 1, 0, -1):
                if tail_lower.endswith(_THINK_OPEN[:length]):
                    tail = tail[:-length]
                    break
            kept.append(tail)
            break
        kept.append(value[position:start])
        end = lowered.find(_THINK_CLOSE, start + len(_THINK_OPEN))
        if end < 0:
            break
        position = end + len(_THINK_CLOSE)
    return "".join(kept).strip()
