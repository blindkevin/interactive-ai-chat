"""Locate persistent app data in both source and compiled builds.

Frozen builds may report a module ``__file__`` inside a bundled or temporary
folder. Persistent files must instead sit next to the executable so they
survive restarts.
"""

from __future__ import annotations

import sys
from pathlib import Path


def data_dir() -> Path:
    """Directory where settings.ini and chatbot.sqlite3 should live."""
    if "__compiled__" in globals() or getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def attachments_dir() -> Path:
    """Directory for image files attached to chat messages."""
    return data_dir() / "attachments"


def attachment_path(stored_name: str) -> Path:
    """Resolve a stored attachment name to its full path."""
    return attachments_dir() / Path(stored_name).name
