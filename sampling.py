"""Sampling parameters that the Settings tab may send to the server.

Only the six sampler names below are ever put in a chat payload. Values are
coerced and clamped to safe ranges so a hand-edited ``settings.ini`` cannot
send a wrong type or an impossible value to the model. A running server is
also asked, once per model, whether it recognises each name; unsupported names
are simply left out.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Iterable

from ollama_client import OllamaClient, OllamaError


@dataclass(frozen=True)
class ParameterSpec:
    """One sampler option exposed in the Settings tab."""

    key: str
    label: str
    description: str
    hint: str
    kind: str
    minimum: float
    maximum: float
    default: float
    step: float
    digits: int

    def coerce(self, value: Any) -> int | float | None:
        """Return a valid typed value, or None when the text cannot be used."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(number):
            return None
        number = max(self.minimum, min(self.maximum, number))
        if self.kind == "int":
            return int(round(number))
        return round(number, self.digits)


PARAMETERS: tuple[ParameterSpec, ...] = (
    ParameterSpec(
        key="top_p",
        label="Top P (top_p)",
        description=(
            "Nucleus sampling: keep only the most likely tokens whose combined "
            "probability reaches this fraction."
        ),
        hint="Lower is safer; 0.90 is a common default.",
        kind="float",
        minimum=0.0,
        maximum=1.0,
        default=0.90,
        step=0.01,
        digits=2,
    ),
    ParameterSpec(
        key="top_k",
        label="Top K (top_k)",
        description="Limit each step to the K most likely tokens.",
        hint="Lower is safer; 40 is common; 0 disables the limit.",
        kind="int",
        minimum=0,
        maximum=1000,
        default=40,
        step=1,
        digits=0,
    ),
    ParameterSpec(
        key="repeat_penalty",
        label="Repeat penalty (repeat_penalty)",
        description="Penalize tokens the model has already used in the reply.",
        hint="1.00 is off; higher values discourage repetition.",
        kind="float",
        minimum=0.0,
        maximum=4.0,
        default=1.10,
        step=0.01,
        digits=2,
    ),
    ParameterSpec(
        key="repeat_last_n",
        label="Repeat last N (repeat_last_n)",
        description="How many recent tokens the repeat penalty looks at.",
        hint="64 is common; -1 uses the whole context.",
        kind="int",
        minimum=-1,
        maximum=65536,
        default=64,
        step=1,
        digits=0,
    ),
    ParameterSpec(
        key="presence_penalty",
        label="Presence penalty (presence_penalty)",
        description="Penalize a token once it has appeared at least one time.",
        hint="0.00 is off; higher values encourage new topics.",
        kind="float",
        minimum=-2.0,
        maximum=2.0,
        default=0.0,
        step=0.05,
        digits=2,
    ),
    ParameterSpec(
        key="frequency_penalty",
        label="Frequency penalty (frequency_penalty)",
        description="Penalize a token in proportion to how often it has appeared.",
        hint="0.00 is off; higher values discourage repeated words.",
        kind="float",
        minimum=-2.0,
        maximum=2.0,
        default=0.0,
        step=0.05,
        digits=2,
    ),
)

BY_KEY = {spec.key: spec for spec in PARAMETERS}
ALLOWED = frozenset(BY_KEY)

_CACHE: dict[tuple[str, int, str], frozenset[str]] = {}
_PROBING: set[tuple[str, int, str]] = set()
_LOCK = threading.RLock()


def has_overrides(settings: dict[str, Any]) -> bool:
    """True when at least one sampler override is enabled in ``settings``."""
    return any(
        str(settings.get(spec.key) or "").strip() for spec in PARAMETERS
    )


def normalize_options(
    settings: dict[str, Any],
    supported: Iterable[str] | None = None,
) -> dict[str, int | float]:
    """Return only valid, explicitly enabled sampler options.

    An empty setting means "use the model's own value" and is skipped. When
    ``supported`` is supplied, names outside that set are skipped as well.
    """
    allowed = ALLOWED if supported is None else ALLOWED.intersection(supported)
    result: dict[str, int | float] = {}
    for spec in PARAMETERS:
        if spec.key not in allowed:
            continue
        raw = settings.get(spec.key)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        value = spec.coerce(text)
        if value is not None:
            result[spec.key] = value
    return result


def _cache_key(host: str, port: int | str, model: str) -> tuple[str, int, str]:
    client = OllamaClient(host, port)
    return (client.host, client.port, (model or "").strip())


def cached_support(host: str, port: int | str, model: str) -> frozenset[str] | None:
    """Return an already-probed support set without doing any I/O."""
    with _LOCK:
        return _CACHE.get(_cache_key(host, port, model))


def probe_support(
    host: str,
    port: int | str,
    model: str,
    *,
    timeout: float = 180.0,
    context: int | None = None,
) -> frozenset[str] | None:
    """Ask the server which sampler names it recognises for ``model``.

    Ollama/xollama validates option types but silently ignores unknown names. Sending
    a deliberately wrong type therefore tells the two cases apart: a known name
    answers with ``option "name" must be of type ...``, an unknown name is
    ignored. The result is cached; None means the server could not be asked.
    ``context`` is forwarded as ``num_ctx`` so a resident model is not reloaded
    just because the probe omitted the chat's context size.
    """
    name = (model or "").strip()
    if not name:
        return frozenset()
    key = _cache_key(host, port, name)
    with _LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
        if key in _PROBING:
            return None
        _PROBING.add(key)
    client = OllamaClient(host, port)
    supported: set[str] = set()
    try:
        for spec in PARAMETERS:
            try:
                if client.probe_option_support(
                    name, spec.key, timeout=timeout, context=context
                ):
                    supported.add(spec.key)
            except OllamaError:
                # Server/model unavailable: keep the static allowlist as the
                # safe fallback instead of caching a misleading empty set.
                return None
    finally:
        with _LOCK:
            _PROBING.discard(key)
    result = frozenset(supported)
    with _LOCK:
        _CACHE[key] = result
    return result


def support_summary(supported: Iterable[str] | None) -> str:
    """Short human-readable list for the Settings status label."""
    if supported is None:
        return "Sampling options: could not be checked; overrides are not sent."
    names = [spec.key for spec in PARAMETERS if spec.key in supported]
    if not names:
        return "Sampling options: none recognised; overrides are not sent."
    if len(names) == len(PARAMETERS):
        return "Sampling options: all six recognised by the server."
    return "Sampling options supported: " + ", ".join(names) + "."


def clear_cache() -> None:
    """Forget probe results, for example after changing models or servers."""
    with _LOCK:
        _CACHE.clear()
