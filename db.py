"""SQLite storage for conversations and messages (plus legacy settings migration)."""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from paths import data_dir
from text_utils import strip_think

DB_PATH = data_dir() / "chatbot.sqlite3"

DEFAULT_SETTINGS: dict[str, str] = {
    "host": "127.0.0.1",
    "port": "11434",
    "model": "",
    "temperature": "0.8",
    "max_tokens": "512",
    "context": "4096",
    "keep_alive": "5m",
    "think": "0",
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


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Database:
    """A small, thread-safe wrapper around one SQLite connection."""

    def __init__(self, path: str | Path = DB_PATH) -> None:
        self.path = str(path)
        self.attachments_dir = Path(self.path).resolve().parent / "attachments"
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        with self._lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA journal_mode = WAL")
            # Keep the WAL small: with the defaults it can reach ~4 MB even for
            # a tiny chat, which looks like a huge database in Explorer.
            self.conn.execute("PRAGMA wal_autocheckpoint = 32")
            self.conn.execute("PRAGMA journal_size_limit = 131072")
            # New databases can give freed pages back instead of keeping them.
            self.conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self._create_schema()
            self._ensure_memory_schema()
            self._compact_once()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                title         TEXT NOT NULL,
                system_prompt TEXT NOT NULL DEFAULT '',
                auto_title    INTEGER NOT NULL DEFAULT 1,
                created_at    TEXT NOT NULL,
                updated_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role            TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content         TEXT NOT NULL,
                created_at      TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);

            CREATE TABLE IF NOT EXISTS message_attachments (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id   INTEGER NOT NULL
                    REFERENCES messages(id) ON DELETE CASCADE,
                kind         TEXT NOT NULL CHECK (kind IN ('image')),
                mime_type    TEXT NOT NULL,
                file_name    TEXT NOT NULL,
                stored_name  TEXT NOT NULL,
                size_bytes   INTEGER NOT NULL DEFAULT 0,
                sha256       TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_message_attachments_message
                ON message_attachments(message_id, id);
            CREATE INDEX IF NOT EXISTS idx_message_attachments_stored
                ON message_attachments(stored_name);

            CREATE TABLE IF NOT EXISTS image_events (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                position        INTEGER NOT NULL,
                action          TEXT NOT NULL CHECK (action IN ('sent', 'removed')),
                file_name       TEXT NOT NULL,
                created_at      TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_image_events_conversation
                ON image_events(conversation_id, position, id);

            CREATE TABLE IF NOT EXISTS settings (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS schema_meta (
                key   TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def _ensure_memory_schema(self) -> None:
        """Add summary columns and a compact FTS index."""
        columns = {
            row["name"]
            for row in self.conn.execute("PRAGMA table_info(conversations)").fetchall()
        }
        if "summary" not in columns:
            self.conn.execute(
                "ALTER TABLE conversations ADD COLUMN summary TEXT NOT NULL DEFAULT ''"
            )
        if "summarized_through" not in columns:
            self.conn.execute(
                "ALTER TABLE conversations "
                "ADD COLUMN summarized_through INTEGER NOT NULL DEFAULT 0"
            )

        # Inserts are indexed from Python so <think> reasoning is never stored.
        # detail=column keeps BM25 but drops per-token positions, which is the
        # largest part of a small FTS5 index.
        self.conn.execute("DROP TRIGGER IF EXISTS message_fts_insert")
        self.conn.execute("DROP TRIGGER IF EXISTS message_fts_update")
        self.conn.execute("DROP TRIGGER IF EXISTS message_fts_delete")

        fts_sql = (
            "CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5("
            "content, tokenize='unicode61 remove_diacritics 2', detail=column)"
        )
        marker = self.conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'fts_compact_v1'"
        ).fetchone()
        exists = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'message_fts'"
        ).fetchone()
        if marker is None or exists is None:
            self.conn.execute("DROP TABLE IF EXISTS message_fts")
            self.conn.execute(fts_sql)
            rows = self.conn.execute(
                "SELECT id, conversation_id, role, content FROM messages"
            ).fetchall()
            for row in rows:
                self._index_message(
                    row["id"], row["conversation_id"], row["role"], row["content"]
                )
            self.conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('fts_compact_v1', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
        else:
            self.conn.execute(fts_sql)

        self.conn.execute(
            "CREATE TRIGGER IF NOT EXISTS message_fts_delete "
            "AFTER DELETE ON messages "
            "BEGIN DELETE FROM message_fts WHERE rowid = old.id; END"
        )
        self.conn.commit()

    def _compact_once(self) -> None:
        """Enable incremental vacuum on existing databases without rebuilding every run."""
        marker = self.conn.execute(
            "SELECT value FROM schema_meta WHERE key = 'incremental_vacuum_v1'"
        ).fetchone()
        if marker is None:
            # New databases already have incremental vacuum; only old ones need
            # a one-time VACUUM to convert the page layout.
            mode = int(self.conn.execute("PRAGMA auto_vacuum").fetchone()[0])
            if mode != 2:
                self.conn.execute("VACUUM")
            self.conn.execute(
                "INSERT INTO schema_meta(key, value) VALUES ('incremental_vacuum_v1', '1') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
            self.conn.commit()
        self.conn.execute("PRAGMA incremental_vacuum")

    def _index_message(
        self, message_id: int, conv_id: int, role: str, content: str
    ) -> None:
        """Index the visible text of one message (never raw reasoning)."""
        del conv_id, role  # only the visible text is indexed; rowid is the message id
        visible = strip_think(content or "").strip()
        if visible:
            self.conn.execute(
                "INSERT INTO message_fts(rowid, content) VALUES (?, ?)",
                (message_id, visible),
            )

    def attachment_path(self, stored_name: str) -> Path:
        """Full path of one stored attachment, confined to the attachments folder."""
        return self.attachments_dir / Path(str(stored_name)).name

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------ settings

    def get_setting(self, key: str, default: str | None = None) -> str | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT value FROM settings WHERE key = ?", (key,)
            ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: Any) -> None:
        with self._lock:
            self.conn.execute(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )
            self.conn.commit()

    def set_settings(self, values: dict[str, Any]) -> None:
        with self._lock:
            self.conn.executemany(
                "INSERT INTO settings(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [(str(k), str(v)) for k, v in values.items()],
            )
            self.conn.commit()

    def get_all_settings(self) -> dict[str, str]:
        with self._lock:
            rows = self.conn.execute("SELECT key, value FROM settings").fetchall()
        result = dict(DEFAULT_SETTINGS)
        result.update({row["key"]: row["value"] for row in rows})
        return result

    # ------------------------------------------------------------- conversations

    def create_conversation(self, title: str = "New chat", system_prompt: str = "") -> int:
        now = _now()
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO conversations(title, system_prompt, auto_title, created_at, updated_at) "
                "VALUES (?, ?, 1, ?, ?)",
                (title, system_prompt, now, now),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def conversation_exists(self, conv_id: int) -> bool:
        with self._lock:
            return (
                self.conn.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)
                ).fetchone()
                is not None
            )

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, title, system_prompt, auto_title, created_at, updated_at "
                "FROM conversations ORDER BY updated_at DESC, id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(self, conv_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT id, title, system_prompt, auto_title, created_at, updated_at "
                "FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
        return dict(row) if row else None

    # -------------------------------------------------------------- memory data

    def get_memory_state(self, conv_id: int) -> dict[str, Any]:
        with self._lock:
            row = self.conn.execute(
                "SELECT summary, summarized_through FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
        if not row:
            return {"summary": "", "summarized_through": 0}
        return {
            "summary": row["summary"] or "",
            "summarized_through": int(row["summarized_through"] or 0),
        }

    def set_conversation_summary(
        self, conv_id: int, summary: str, summarized_through: int
    ) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET summary = ?, summarized_through = ? WHERE id = ?",
                (summary, int(summarized_through), conv_id),
            )
            self.conn.commit()

    def clear_conversation_summary(self, conv_id: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET summary = '', summarized_through = 0 WHERE id = ?",
                (conv_id,),
            )
            self.conn.commit()

    def search_messages(
        self, conv_id: int, fts_query: str, limit: int = 10
    ) -> list[dict[str, Any]]:
        """Rank saved messages with SQLite FTS5 for keyword recall."""
        if not fts_query.strip():
            return []
        with self._lock:
            try:
                rows = self.conn.execute(
                    "SELECT m.id, m.role, m.content, m.created_at "
                    "FROM message_fts JOIN messages AS m ON m.id = message_fts.rowid "
                    "WHERE message_fts MATCH ? AND m.conversation_id = ? "
                    "ORDER BY bm25(message_fts), m.id LIMIT ?",
                    (fts_query, conv_id, max(1, int(limit))),
                ).fetchall()
            except sqlite3.OperationalError:
                # A malformed user query should never break chat.
                return []
        return [dict(row) for row in rows]

    def update_title(self, conv_id: int, title: str, auto_title: bool = False) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations SET title = ?, auto_title = ?, updated_at = ? WHERE id = ?",
                (title, int(auto_title), _now(), conv_id),
            )
            self.conn.commit()

    def update_system_prompt(self, conv_id: int, prompt: str) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE conversations "
                "SET system_prompt = ?, summary = '', summarized_through = 0, updated_at = ? "
                "WHERE id = ?",
                (prompt, _now(), conv_id),
            )
            self.conn.commit()

    def delete_conversation(self, conv_id: int) -> None:
        with self._lock:
            stored = [
                row["stored_name"]
                for row in self.conn.execute(
                    "SELECT a.stored_name FROM message_attachments a "
                    "JOIN messages m ON m.id = a.message_id "
                    "WHERE m.conversation_id = ?",
                    (conv_id,),
                ).fetchall()
            ]
            self.conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self.conn.commit()
        self._prune_attachment_files(stored)

    # ------------------------------------------------------------------- messages

    def update_message(self, message_id: int, content: str) -> dict[str, Any] | None:
        """Replace one message's text, refresh its FTS row and clear the summary."""
        text = content or ""
        now = _now()
        with self._lock:
            row = self.conn.execute(
                "SELECT conversation_id, role FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if row is None:
                return None
            conv_id = int(row["conversation_id"])
            self.conn.execute(
                "UPDATE messages SET content = ? WHERE id = ?", (text, message_id)
            )
            self.conn.execute("DELETE FROM message_fts WHERE rowid = ?", (message_id,))
            self._index_message(message_id, conv_id, row["role"], text)
            self.conn.execute(
                "UPDATE conversations "
                "SET summary = '', summarized_through = 0, updated_at = ? WHERE id = ?",
                (now, conv_id),
            )
            self.conn.commit()
        return {"conversation_id": conv_id, "role": row["role"], "content": text}

    def delete_message(self, message_id: int) -> bool:
        """Delete one message and its FTS row; clear the derived summary."""
        with self._lock:
            row = self.conn.execute(
                "SELECT conversation_id FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if row is None:
                return False
            conv_id = int(row["conversation_id"])
            attachments = self.conn.execute(
                "SELECT stored_name, file_name FROM message_attachments WHERE message_id = ?",
                (message_id,),
            ).fetchall()
            stored = [item["stored_name"] for item in attachments]
            file_names = [item["file_name"] for item in attachments]
            now = _now()
            self.conn.execute("DELETE FROM messages WHERE id = ?", (message_id,))
            self.conn.execute(
                "DELETE FROM image_events "
                "WHERE conversation_id = ? AND position = ? AND action = 'sent'",
                (conv_id, message_id),
            )
            for name in dict.fromkeys(file_names):
                if name:
                    self.conn.execute(
                        "INSERT INTO image_events"
                        "(conversation_id, position, action, file_name, created_at) "
                        "VALUES (?, ?, 'removed', ?, ?)",
                        (conv_id, message_id, name, now),
                    )
            self.conn.execute(
                "UPDATE conversations "
                "SET summary = '', summarized_through = 0, updated_at = ? WHERE id = ?",
                (now, conv_id),
            )
            self.conn.commit()
            self._prune_attachment_files(stored)
            return True

    def _prune_attachment_files(self, stored_names: Iterable[str]) -> None:
        """Delete attachment files that no message references any more."""
        for name in dict.fromkeys(stored_names):
            if not name:
                continue
            with self._lock:
                still_used = self.conn.execute(
                    "SELECT 1 FROM message_attachments WHERE stored_name = ? LIMIT 1", (name,)
                ).fetchone()
            if still_used is None:
                try:
                    self.attachment_path(str(name)).unlink(missing_ok=True)
                except OSError:
                    pass

    def add_message(self, conv_id: int, role: str, content: str) -> int:
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unknown role: {role}")
        now = _now()
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO messages(conversation_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (conv_id, role, content, now),
            )
            self._index_message(int(cur.lastrowid), conv_id, role, content)
            self.conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id)
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def add_attachment(
        self,
        message_id: int,
        mime_type: str,
        file_name: str,
        stored_name: str,
        size_bytes: int,
        sha256: str,
    ) -> int:
        """Record one image file belonging to a saved message."""
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO message_attachments"
                "(message_id, kind, mime_type, file_name, stored_name, size_bytes, sha256) "
                "VALUES (?, 'image', ?, ?, ?, ?, ?)",
                (
                    int(message_id), str(mime_type), str(file_name), str(stored_name),
                    int(size_bytes), str(sha256),
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def add_attachments(
        self, message_id: int, attachments: Iterable[dict[str, Any]]
    ) -> int:
        """Record all image files for one message in a single transaction."""
        rows = []
        for item in attachments:
            if str(item.get("kind", "image")) != "image":
                continue
            rows.append(
                (
                    int(message_id),
                    str(item.get("mime_type") or "image/png"),
                    str(item.get("file_name") or "image"),
                    str(item.get("stored_name") or ""),
                    int(item.get("size_bytes") or 0),
                    str(item.get("sha256") or ""),
                )
            )
        if not rows:
            return 0
        with self._lock:
            self.conn.executemany(
                "INSERT INTO message_attachments"
                "(message_id, kind, mime_type, file_name, stored_name, size_bytes, sha256) "
                "VALUES (?, 'image', ?, ?, ?, ?, ?)",
                rows,
            )
            self.conn.commit()
        return len(rows)

    def add_image_event(
        self, conv_id: int, position: int, action: str, file_name: str
    ) -> int:
        """Record one image action at a point in the conversation timeline."""
        return self.add_image_events(conv_id, position, action, [file_name])

    def add_image_events(
        self,
        conv_id: int,
        position: int,
        action: str,
        file_names: Iterable[str],
    ) -> int:
        """Record several image actions in one transaction."""
        if action not in ("sent", "removed"):
            raise ValueError(f"Unknown image action: {action}")
        now = _now()
        rows = [
            (int(conv_id), int(position), action, str(name), now)
            for name in dict.fromkeys(file_names)
            if str(name).strip()
        ]
        if not rows:
            return 0
        with self._lock:
            self.conn.executemany(
                "INSERT INTO image_events"
                "(conversation_id, position, action, file_name, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
            self.conn.commit()
        return len(rows)

    def get_image_events(self, conv_id: int) -> list[dict[str, Any]]:
        """Return image timeline events in conversation order."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, conversation_id, position, action, file_name, created_at "
                "FROM image_events WHERE conversation_id = ? ORDER BY position, id",
                (conv_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_attachments_map(self, message_ids: Iterable[int]) -> dict[int, list[dict[str, Any]]]:
        """Return attachments grouped by message id, in insertion order."""
        ids = [int(value) for value in message_ids]
        if not ids:
            return {}
        marks = ",".join("?" for _ in ids)
        with self._lock:
            rows = self.conn.execute(
                f"SELECT id, message_id, kind, mime_type, file_name, stored_name, "
                f"size_bytes, sha256 FROM message_attachments "
                f"WHERE message_id IN ({marks}) ORDER BY message_id, id",
                ids,
            ).fetchall()
        result: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            result.setdefault(int(row["message_id"]), []).append(dict(row))
        return result

    def attachment_reference_count(self, stored_name: str) -> int:
        with self._lock:
            return int(
                self.conn.execute(
                    "SELECT COUNT(*) FROM message_attachments WHERE stored_name = ?",
                    (str(stored_name),),
                ).fetchone()[0]
            )

    def get_messages(self, conv_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY id ASC",
                (conv_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def has_user_message(self, conv_id: int) -> bool:
        with self._lock:
            return (
                self.conn.execute(
                    "SELECT 1 FROM messages WHERE conversation_id = ? AND role = 'user' LIMIT 1",
                    (conv_id,),
                ).fetchone()
                is not None
            )

    def count_messages(self) -> int:
        with self._lock:
            return int(self.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])

    def iter_all_messages(self) -> Iterable[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT id, conversation_id, role, content, created_at FROM messages ORDER BY id"
            ).fetchall()
        return [dict(row) for row in rows]
