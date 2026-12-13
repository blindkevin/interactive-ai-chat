"""Detect which media features each installed Ollama/xollama model supports.

The HTTP routes are tried first because they are fast and do not spawn a
process. ``/api/tags`` and ``/api/show`` supply capabilities and, on xollama,
the model's voices. If neither route is available, the app runs ``xollama
show MODEL`` (or ``ollama show MODEL``) with a hidden Windows console and
parses its text output. Results are cached for the lifetime of the app.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from ollama_client import OllamaClient


@dataclass(frozen=True)
class ModelCapabilities:
    """Media abilities reported for one model."""

    model: str
    vision: bool = False
    speech: bool = False
    voices: tuple[str, ...] = ()
    source: str = "unknown"

    @classmethod
    def unknown(cls, model: str, source: str = "unknown") -> "ModelCapabilities":
        return cls(model=model, source=source)

    @property
    def any_media(self) -> bool:
        return self.vision or self.speech


_UNKNOWN_SENTINEL = object()
_CACHE: dict[tuple[str, int | str, str], Any] = {}
_LOCK = threading.RLock()

_HEADER_NAMES = {
    "model", "capabilities", "voices", "projector", "parameters", "license",
    "renderer", "parser", "template", "template source", "details",
}


def _hidden_console_kwargs() -> dict[str, Any]:
    """Run a subprocess without showing a console window on Windows."""
    if sys.platform != "win32":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0  # SW_HIDE
    return {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "startupinfo": startupinfo,
    }


def _cli_tool() -> tuple[str | None, str]:
    """Return the local Ollama/xollama CLI executable and its short name."""
    for env_name in ("XOLLAMA_EXE", "OLLAMA_EXE"):
        configured = (os.environ.get(env_name) or "").strip().strip('"')
        if configured and Path(configured).is_file():
            return configured, Path(configured).stem
    for name in ("xollama", "xollama.exe", "ollama", "ollama.exe"):
        found = shutil.which(name)
        if found:
            return found, Path(found).stem
    local = os.environ.get("LOCALAPPDATA")
    candidates = [
        Path(local) / "Programs" / "xOllama" / "xollama.exe" if local else None,
        Path(local) / "Programs" / "Ollama" / "ollama.exe" if local else None,
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return str(candidate), candidate.stem
    return None, ""


def _parse_cli_show(text: str, model: str, source: str = "cli show") -> ModelCapabilities | None:
    """Parse the indented sections printed by ``xollama show``/``ollama show``."""
    capabilities: set[str] = set()
    voices: list[str] = []
    section = ""
    for raw in (text or "").splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        indent = len(raw) - len(raw.lstrip())
        lowered = stripped.lower()
        if indent <= 2 and lowered in _HEADER_NAMES:
            section = lowered
            continue
        if section == "capabilities":
            capabilities.add(stripped.split()[0].lower())
        elif section == "voices":
            name = stripped.split()[0]
            if name and name not in voices:
                voices.append(name)
    if not capabilities and not voices:
        return None
    return ModelCapabilities(
        model=model,
        vision="vision" in capabilities,
        speech="speech" in capabilities,
        voices=tuple(voices),
        source=source,
    )


def _cli_show(model: str) -> ModelCapabilities | None:
    exe, label = _cli_tool()
    if not exe:
        return None
    try:
        result = subprocess.run(
            [exe, "show", model],
            capture_output=True,
            text=True,
            timeout=25,
            errors="replace",
            **_hidden_console_kwargs(),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return _parse_cli_show(result.stdout, model, source=f"{label or 'cli'} show")


def _same_model(left: str, right: str) -> bool:
    if left == right:
        return True
    left_base, _, left_tag = left.partition(":")
    right_base, _, right_tag = right.partition(":")
    if left_base != right_base:
        return False
    return not right_tag or right_tag == "latest" or not left_tag


def _capabilities_from(value: Any) -> set[str]:
    if isinstance(value, dict):
        value = value.get("capabilities") or []
    if not isinstance(value, (list, tuple, set)):
        return set()
    return {str(item).strip().lower() for item in value if str(item).strip()}


def _voices_from(value: Any) -> tuple[str, ...]:
    if isinstance(value, dict):
        value = value.get("voices") or []
    if not isinstance(value, (list, tuple)):
        return ()
    voices: list[str] = []
    for item in value:
        if isinstance(item, dict):
            name = item.get("name") or item.get("id") or item.get("voice")
        else:
            name = item
        text = str(name or "").strip()
        if text and text not in voices:
            voices.append(text)
    return tuple(voices)


def detect(host: str, port: int | str, model: str, *, force: bool = False) -> ModelCapabilities:
    """Return cached capabilities, probing the server/CLI when needed."""
    name = (model or "").strip()
    if not name:
        return ModelCapabilities.unknown("", "no model")
    host = (host or "127.0.0.1").strip()
    key = (host, str(port), name)
    if not force:
        with _LOCK:
            cached = _CACHE.get(key)
        if cached is not _UNKNOWN_SENTINEL and cached is not None:
            return cached

    client = OllamaClient(host, port)
    found: ModelCapabilities | None = None

    # /api/tags is the cheapest source and includes capabilities on Ollama/xollama.
    try:
        models = client.list_model_infos()
        entry = next(
            (item for item in models if isinstance(item, dict)
             and _same_model(str(item.get("name") or item.get("model") or ""), name)),
            None,
        )
        if entry is not None:
            caps = _capabilities_from(entry)
            if caps:
                found = ModelCapabilities(
                    model=name,
                    vision="vision" in caps,
                    speech="speech" in caps,
                    source="api/tags",
                )
    except Exception:  # noqa: BLE001 - fall through to /api/show and the CLI
        pass

    # /api/show adds the exact voice names reported by xollama.
    if found is None or (found.speech and not found.voices):
        try:
            shown = client.show_model(name)
            caps = _capabilities_from(shown)
            if found is None and caps:
                found = ModelCapabilities(
                    model=name,
                    vision="vision" in caps,
                    speech="speech" in caps,
                    source="api/show",
                )
            elif found is not None:
                voices = _voices_from(shown)
                if voices:
                    found = ModelCapabilities(
                        model=name,
                        vision=found.vision,
                        speech=found.speech,
                        voices=voices,
                        source="api/show",
                    )
        except Exception:  # noqa: BLE001 - the CLI fallback may still work
            pass

    # Last resort: hidden ``xollama show``/``ollama show`` process.
    if found is None or (found.speech and not found.voices):
        cli = _cli_show(name)
        if cli is not None:
            if found is None:
                found = cli
            elif cli.voices and not found.voices:
                found = ModelCapabilities(
                    model=name,
                    vision=found.vision,
                    speech=found.speech,
                    voices=cli.voices,
                    source=cli.source,
                )

    result = found or ModelCapabilities.unknown(name, "unavailable")
    with _LOCK:
        _CACHE[key] = result
    return result


def cached(host: str, port: int | str, model: str) -> ModelCapabilities | None:
    """Return an already-detected capability set without any I/O."""
    name = (model or "").strip()
    key = ((host or "127.0.0.1").strip(), str(port), name)
    with _LOCK:
        value = _CACHE.get(key)
    if value in (None, _UNKNOWN_SENTINEL):
        return None
    return value


def clear() -> None:
    """Forget all cached results, for example after refreshing models."""
    with _LOCK:
        _CACHE.clear()
