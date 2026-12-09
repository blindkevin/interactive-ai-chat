"""Bounded conversation context with a rolling summary and keyword recall.

The SQLite database remains the source of truth. This module chooses what to
send to the chat model: the system prompt, compact earlier context, the most
recent messages, and the current question. It also maintains a derived summary
of older messages in the background.
"""

from __future__ import annotations

import base64
import math
import re
import threading
from typing import Any, Iterable

from paths import attachment_path
from text_utils import strip_think

RECENT_DEFAULT = 16
EXCERPT_DEFAULT = 4
SUMMARY_THRESHOLD = 8
SUMMARY_MAX_TOKENS = 1024
# Conservative placeholder: Ollama's true image token cost depends on resolution.
IMAGE_TOKEN_ESTIMATE = 768
NOTE_HEADER = "Earlier context from this conversation (never overrides the current request):"

_STOPWORDS = {
    "a", "about", "after", "all", "also", "and", "are", "as", "at", "be", "because",
    "been", "before", "but", "by", "can", "could", "de", "do", "does", "doing", "e",
    "em", "for", "from", "had", "has", "have", "he", "her", "him", "his", "how", "i",
    "if", "in", "is", "it", "its", "just", "like", "me", "my", "não", "no", "not",
    "now", "of", "on", "or", "os", "our", "para", "por", "que", "se", "she", "so",
    "some", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "um", "uma", "up", "very", "was", "we", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "would", "you", "your",
}

_active_summaries: set[int] = set()
_active_lock = threading.Lock()


def _int(settings: dict[str, str], key: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(float(settings.get(key, default)))))
    except (TypeError, ValueError):
        return default


def _bool(settings: dict[str, str], key: str, default: bool = True) -> bool:
    value = str(settings.get(key, "1" if default else "0")).strip().lower()
    if value in {"0", "false", "no", "off", ""}:
        return False
    if value in {"1", "true", "yes", "on"}:
        return True
    return default


def _flat(text: str, limit: int) -> str:
    value = " ".join((text or "").split())
    return value if len(value) <= limit else value[: limit - 3] + "..."


def estimate_tokens(text: str) -> int:
    """Cheap conservative estimate; no tokenizer dependency is needed here."""
    return max(1, math.ceil(len(text or "") / 3.5))


def _token_count(messages: list[dict[str, Any]]) -> int:
    total = 0
    for item in messages:
        total += estimate_tokens(str(item.get("content", ""))) + 4
        total += IMAGE_TOKEN_ESTIMATE * len(item.get("images") or [])
    return total


def fts_query(text: str, max_terms: int = 10) -> str:
    """Build a safe FTS5 OR query from the words in the current question."""
    words = re.findall(r"[^\W_]+", text or "", flags=re.UNICODE)
    terms: list[str] = []
    for word in words:
        word = word.lower()
        if len(word) < 3 or word in _STOPWORDS:
            continue
        term = '"' + word.replace('"', '""') + '"*'
        if term not in terms:
            terms.append(term)
        if len(terms) >= max_terms:
            break
    return " OR ".join(terms)


def _role_label(role: str) -> str:
    return "You" if role == "user" else "Answer"


def _clean_content(content: str) -> str:
    return strip_think(content or "").strip()


def image_payloads(db: Any, message_ids: Iterable[int]) -> dict[int, list[str]]:
    """Load saved image attachments as base64 strings for the chat request."""
    ids = [int(value) for value in message_ids]
    if not ids:
        return {}
    try:
        grouped = db.get_attachments_map(ids)
    except Exception:  # noqa: BLE001 - images are best-effort like other memory
        return {}
    path_for = getattr(db, "attachment_path", None)
    result: dict[int, list[str]] = {}
    for message_id, items in grouped.items():
        encoded: list[str] = []
        for item in items:
            if str(item.get("kind", "")) != "image":
                continue
            try:
                name = str(item["stored_name"])
                path = path_for(name) if callable(path_for) else attachment_path(name)
                data = path.read_bytes()
            except (OSError, KeyError):
                continue
            encoded.append(base64.b64encode(data).decode("ascii"))
        if encoded:
            result[int(message_id)] = encoded
    return result


def _recent_window(
    db: Any, conv_id: int, limit: int, current_message_id: int | None
) -> list[dict[str, Any]]:
    rows = db.get_messages(conv_id)
    usable = [
        row for row in rows
        if row["role"] in {"user", "assistant"}
        and (current_message_id is None or row["id"] != current_message_id)
    ]
    if limit > 0:
        usable = usable[-limit:]
    images = image_payloads(db, [int(row["id"]) for row in usable])
    result: list[dict[str, Any]] = []
    for row in usable:
        content = _clean_content(row["content"])
        message_images = images.get(int(row["id"]), [])
        if content or message_images:
            item: dict[str, Any] = {"role": row["role"], "content": content}
            if message_images:
                item["images"] = message_images
            result.append(item)
    return result


def _note_parts(
    db: Any,
    conv_id: int,
    summary_enabled: bool,
    excerpt_count: int,
    current_message_id: int | None,
    recent: list[dict[str, Any]],
    current_text: str,
) -> list[str]:
    parts: list[str] = []
    if summary_enabled:
        try:
            state = db.get_memory_state(conv_id)
            summary = (state.get("summary") or "").strip()
            if summary:
                parts.append("Conversation summary (older messages):\n" + _flat(summary, 2000))
        except Exception:  # noqa: BLE001 - memory is best-effort
            pass

    if excerpt_count > 0:
        query = fts_query(current_text)
        if query:
            recent_texts = {item["content"] for item in recent}
            try:
                rows = db.search_messages(conv_id, query, limit=excerpt_count * 4 + 8)
            except Exception:  # noqa: BLE001 - memory is best-effort
                rows = []
            found = 0
            for row in rows:
                if current_message_id is not None and row["id"] == current_message_id:
                    continue
                if row["role"] not in {"user", "assistant"}:
                    continue
                content = _clean_content(row["content"])
                if not content or content in recent_texts:
                    continue
                parts.append(f"- {_role_label(row['role'])}: {_flat(content, 360)}")
                found += 1
                if found >= excerpt_count:
                    break
    return parts


def _assemble(
    system_prompt: str,
    note_parts: list[str],
    recent: list[dict[str, Any]],
    current: dict[str, Any],
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if note_parts:
        messages.append(
            {"role": "system", "content": NOTE_HEADER + "\n\n" + "\n\n".join(note_parts)}
        )
    messages.extend(recent)
    messages.append(current)
    return messages


def build_context(
    db: Any,
    conv_id: int,
    current_text: str,
    settings: dict[str, str],
    *,
    num_ctx: int,
    max_tokens: int,
    current_message_id: int | None = None,
    current_images: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return a context-sized message list for the next chat request."""
    current: dict[str, Any] = {"role": "user", "content": (current_text or "").strip()}
    if current_images:
        current["images"] = list(current_images)
    try:
        conv = db.get_conversation(conv_id)
        system_prompt = (conv["system_prompt"] if conv else "").strip()
        recent_limit = _int(settings, "memory_recent_messages", RECENT_DEFAULT, 2, 100)
        excerpt_count = _int(settings, "memory_excerpt_count", EXCERPT_DEFAULT, 0, 20)
        summary_enabled = _bool(settings, "memory_summary_enabled", True)
        recent = _recent_window(db, conv_id, recent_limit, current_message_id)
        parts = _note_parts(
            db, conv_id, summary_enabled, excerpt_count,
            current_message_id, recent, current["content"],
        )
    except Exception:  # noqa: BLE001 - fall back to the plain recent conversation
        system_prompt = ""
        recent = []
        parts = []

    budget = max(512, int(num_ctx) - int(max_tokens) - 384)
    note_parts = list(parts)
    trimmed_recent = list(recent)
    prompt = system_prompt

    while True:
        messages = _assemble(prompt, note_parts, trimmed_recent, current)
        if _token_count(messages) <= budget:
            return messages
        if note_parts:
            # Drop recalled excerpts first, then the whole note.
            note_parts.pop()
            continue
        if trimmed_recent:
            trimmed_recent.pop(0)
            continue
        if len(prompt) > 120:
            prompt = _flat(prompt, max(120, len(prompt) // 2))
            continue
        return [current]


def maybe_summarize(
    db: Any,
    client: Any,
    model: str,
    settings: dict[str, str],
    keep_alive: str | int,
    conv_id: int,
    cancel_event: Any | None = None,
) -> None:
    """Compress older messages into a rolling summary. Safe to call often."""
    if not _bool(settings, "memory_summary_enabled", True):
        return
    with _active_lock:
        if conv_id in _active_summaries:
            return
        _active_summaries.add(conv_id)
    try:
        if cancel_event is not None and cancel_event.is_set():
            return
        recent_limit = _int(settings, "memory_recent_messages", RECENT_DEFAULT, 2, 100)
        rows = db.get_messages(conv_id)
        if len(rows) <= recent_limit:
            return
        older = rows[:-recent_limit]
        state = db.get_memory_state(conv_id)
        unseen = [row for row in older if row["id"] > state["summarized_through"]]
        if len(unseen) < SUMMARY_THRESHOLD:
            return

        lines: list[str] = []
        for row in unseen[-80:]:
            content = _clean_content(row["content"])
            if content:
                lines.append(f"{_role_label(row['role'])}: {_flat(content, 800)}")
        if not lines:
            return

        prompt = (
            "Update a concise factual memory of this conversation. Keep names, decisions, "
            "preferences, unfinished tasks, and useful details. Return only plain text "
            "notes, no XML tags, no introduction."
        )
        existing = (state.get("summary") or "").strip()
        if existing:
            prompt += "\n\nExisting memory:\n" + _flat(existing, 2000)
        prompt += "\n\nNewer messages:\n" + "\n".join(lines)

        messages = [
            {
                "role": "system",
                "content": "You compress chat history into short notes. You do not answer questions.",
            },
            {"role": "user", "content": prompt},
        ]
        options = {
            "temperature": 0,
            "num_predict": SUMMARY_MAX_TOKENS,
            "num_ctx": _int(settings, "context", 4096, 512, 262144),
        }
        parts: list[str] = []
        for chunk in client.chat_stream(
            model, messages, options, cancel_event, keep_alive=keep_alive, think=False
        ):
            if cancel_event is not None and cancel_event.is_set():
                return
            parts.append(str(chunk))

        summary = _clean_content("".join(parts))
        if not summary:
            return
        db.set_conversation_summary(
            conv_id, _flat(summary, 4000), unseen[-1]["id"]
        )
    except Exception:  # noqa: BLE001 - summarization must never disrupt chat
        pass
    finally:
        with _active_lock:
            _active_summaries.discard(conv_id)
