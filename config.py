"""INI-backed settings storage.

Settings live in ``settings.ini`` beside the app. The file is read on startup
and rewritten whenever a Settings control changes. SQLite keeps only
conversations and messages.
"""

from __future__ import annotations

import threading
from configparser import ConfigParser
from pathlib import Path
from typing import Any

from paths import data_dir

INI_PATH = data_dir() / "settings.ini"
SECTION = "Settings"

DEFAULTS: dict[str, str] = {
    "host": "127.0.0.1",
    "port": "11434",
    "model": "",
    "temperature": "0.8",
    "max_tokens": "512",
    "context": "4096",
    "keep_alive": "5m",
    "think": "0",
    # Empty means "use the model's own value"; the Settings tab only sends
    # these sampler options when its Override box is checked.
    "top_p": "",
    "top_k": "",
    "repeat_penalty": "",
    "repeat_last_n": "",
    "presence_penalty": "",
    "frequency_penalty": "",
    "memory_recent_messages": "16",
    "memory_excerpt_count": "4",
    "memory_summary_enabled": "1",
    "ptts_language": "pt",
    "ptts_voice": "Davi",
    "ptts_rate": "0",
    "auto_speak": "0",
}

# Old speech/transcription settings are no longer used; drop them on write.
# Speech now uses the bundled offline Phonon model; audio transcription was
# removed entirely.
LEGACY_TTS_KEYS = (
    "tts_model",
    "tts_voice",
    "tts_speed",
    "tts_format",
    "tts_sample_rate",
    "transcription_model",
    "edge_voice",
    "edge_rate",
)


class SettingsStore:
    def __init__(self, path: str | Path = INI_PATH) -> None:
        self.path = Path(path)
        self.was_missing = not self.path.exists()
        self._lock = threading.RLock()
        # Rates such as "+0%" must be stored literally, not as interpolation.
        self._parser = ConfigParser(interpolation=None)
        self._read()

    def _read(self) -> None:
        with self._lock:
            self._parser.clear()
            self._parser[SECTION] = {}
            if self.path.exists():
                self._parser.read(self.path, encoding="utf-8")
            if SECTION not in self._parser:
                self._parser[SECTION] = {}
            changed = False
            for key, value in DEFAULTS.items():
                if key not in self._parser[SECTION]:
                    self._parser[SECTION][key] = value
                    changed = True
            for key in LEGACY_TTS_KEYS:
                if key in self._parser[SECTION]:
                    del self._parser[SECTION][key]
                    changed = True
            if changed or self.was_missing:
                self._write()

    def _write(self) -> None:
        temporary = self.path.with_name(self.path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write("# Interactive AI Chat settings. Edit while the app is closed.\n")
            handle.write("# The app rewrites this file when Settings change.\n")
            self._parser.write(handle)
        temporary.replace(self.path)

    def get_all(self) -> dict[str, str]:
        with self._lock:
            return {
                key: self._parser[SECTION].get(key, default)
                for key, default in DEFAULTS.items()
            }

    def get(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            return self._parser[SECTION].get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._parser[SECTION][key] = str(value)
            self._write()

    def set_settings(self, values: dict[str, Any]) -> None:
        with self._lock:
            for key, value in values.items():
                self._parser[SECTION][key] = str(value)
            self._write()

    def migrate_from(self, values: dict[str, Any]) -> None:
        """Copy old database settings into the INI file on first run."""
        with self._lock:
            for key, value in values.items():
                if key in DEFAULTS:
                    self._parser[SECTION][key] = str(value)
            self._write()
