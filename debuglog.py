"""Small best-effort log for diagnosing compiled-build failures.

The standalone executable has no console, so runtime failures would otherwise
be invisible. The log is written beside settings.ini/chatbot.sqlite3 and never
raises, so logging can never break chat generation.
"""

from __future__ import annotations

import threading
from datetime import datetime

from paths import data_dir

_LOG_PATH = data_dir() / "chatbot.log"
_LOCK = threading.Lock()
_MAX_BYTES = 1_000_000


def write(message: str) -> None:
    """Append one timestamped line to chatbot.log, ignoring all failures."""
    try:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}\n"
        with _LOCK:
            if _LOG_PATH.exists() and _LOG_PATH.stat().st_size > _MAX_BYTES:
                _LOG_PATH.write_text("", encoding="utf-8")
            with _LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception:  # noqa: BLE001 - diagnostics must never stop the app
        pass
