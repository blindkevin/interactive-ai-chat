"""Reusable chat panel: message list, prompt editor, composer and streaming worker."""

from __future__ import annotations

import base64
import hashlib
import mimetypes
import threading
import time
from pathlib import Path
from typing import Any, Callable

import wx

import a11y
import capabilities
import debuglog
import memory
import sampling
import speech
from ollama_client import MODEL_LOAD_TIMEOUT, OllamaClient, OllamaError
from paths import attachments_dir, attachment_path
from text_utils import strip_think

MAX_PENDING_IMAGES = 4
MAX_IMAGE_BYTES = 12 * 1024 * 1024
DEFAULT_IMAGE_PROMPT = "Describe this image in detail."
IMAGE_WILDCARD = (
    "Image files (*.png;*.jpg;*.jpeg;*.webp;*.gif)|"
    "*.png;*.jpg;*.jpeg;*.webp;*.gif|All files|*.*"
)


def _flat(text: str, limit: int = 160) -> str:
    value = (text or "").replace("\r", " ").replace("\n", " ").strip()
    return value if len(value) <= limit else value[: limit - 3] + "..."


def _attachment_note(items: list[dict[str, Any]], limit: int = 80) -> str:
    """Short visible note that a message carried image attachments."""
    if not items:
        return ""
    names = [str(item.get("file_name") or "image") for item in items[:2]]
    text = ", ".join(names)
    if len(items) > 2:
        text += f" (+{len(items) - 2})"
    return f"[image: {_flat(text, limit)}] "


def _attachments_dir(db: Any):
    """Attachment folder for this chat, normally beside the SQLite database."""
    value = getattr(db, "attachments_dir", None)
    return value if value is not None else attachments_dir()


def _attachment_path(db: Any, stored_name: str):
    """Resolve a stored image name using the database when it provides one."""
    path_for = getattr(db, "attachment_path", None)
    if callable(path_for):
        return path_for(stored_name)
    return attachment_path(stored_name)


def _role_name(role: str) -> str:
    """Spoken role name for announcements; answers are not labelled 'AI'."""
    return "You" if role == "user" else "Answer"


def _list_prefix(role: str) -> str:
    """Visible prefix in the message list; answers show only their text."""
    return "You: " if role == "user" else ""


class ChatPanel(wx.Panel):
    """Can be embedded in the main tab or in a standalone chat window."""

    def __init__(
        self,
        parent: wx.Window,
        db: Any,
        settings_provider: Callable[[], dict[str, str]],
        conv_id: int | None = None,
        on_changed: Callable[[int], None] | None = None,
        on_status: Callable[[str], None] | None = None,
        ready_event: threading.Event | None = None,
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.settings_provider = settings_provider
        self.on_changed = on_changed
        self.on_status = on_status
        self._ready_event = ready_event
        self.conv_id = conv_id

        self._loading = False
        self._alive = True
        self._streaming = False
        self._speaking = False
        self._stream_item_index = -1
        self._cancel_event = threading.Event()
        self._speak_cancel_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._messages: list[dict[str, Any]] = []
        self._attachments_by_message: dict[int, list[dict[str, Any]]] = {}
        self._image_events: list[dict[str, Any]] = []
        self._pending_images: list[dict[str, Any]] = []
        self._timeline: list[dict[str, Any]] = []
        self._capabilities = capabilities.ModelCapabilities.unknown("")
        self._capability_key: tuple[str, str, str] | None = None
        self._detecting_capabilities: set[tuple[str, str, str]] = set()

        self._build_ui()
        self.refresh_capabilities()
        if conv_id is not None:
            self.set_conversation(conv_id)
        else:
            self.set_status("Create or select a conversation to start chatting.")

    # ---------------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        main = wx.BoxSizer(wx.VERTICAL)

        prompt_label = wx.StaticText(self, label="System prompt / roleplay (per conversation)")
        a11y.label(
            prompt_label,
            "System prompt for this conversation",
            "Describe a persona or scene. Leave empty for a normal chat.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
        )
        main.Add(prompt_label, 0, wx.TOP | wx.LEFT, 8)
        self.prompt = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_RICH2 | wx.TE_WORDWRAP,
            size=(-1, 64),
        )
        a11y.label(
            self.prompt,
            "System prompt for this conversation",
            "Describe a persona or scene. Leave empty for a normal chat.",
            role=wx.ROLE_SYSTEM_TEXT,
            value_getter=self.prompt.GetValue,
        )
        main.Add(self.prompt, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        messages_label = wx.StaticText(
            self,
            label=(
                "Conversation  "
                "(Menu / Shift+F10: attach image, remove image, speak, copy, edit, delete, regenerate)"
            ),
        )
        a11y.label(
            messages_label,
            "Conversation",
            "Messages plus image actions in the order they happened. "
            "Reasoning in <think> tags is hidden.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
        )
        main.Add(messages_label, 0, wx.LEFT, 8)
        self.messages_list = wx.ListBox(
            self,
            style=wx.LB_SINGLE | wx.LB_ALWAYS_SB,
            size=(-1, 220),
        )
        a11y.label(
            self.messages_list,
            "Conversation in the selected chat",
            "Use Up and Down arrow keys to select a message or an image action. Sent and removed "
            "images appear as 'image sent: filename' or 'image removed: filename' exactly "
            "where they happened; 'image ready: filename' waits for the next message. Press the "
            "Menu key or Shift+F10 to attach an image, remove the selected pending image, speak, "
            "stop speech, copy, edit or delete the selected message, or regenerate the last answer.",
            role=wx.ROLE_SYSTEM_LIST,
            shortcut="Menu/Shift+F10",
        )
        main.Add(self.messages_list, 2, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        detail_label = wx.StaticText(self, label="Selected message or image")
        a11y.label(detail_label, "Selected message or image", role=wx.ROLE_SYSTEM_STATICTEXT)
        main.Add(detail_label, 0, wx.LEFT, 8)
        self.detail = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_RICH2 | wx.TE_WORDWRAP,
            size=(-1, 90),
        )
        a11y.label(
            self.detail,
            "Details of the selected message or pending image",
            "Read-only. Use Up and Down in the Messages list to change it.",
            role=wx.ROLE_SYSTEM_TEXT,
            value_getter=self.detail.GetValue,
        )
        main.Add(self.detail, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        composer = wx.BoxSizer(wx.HORIZONTAL)
        self.input = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_PROCESS_ENTER | wx.TE_RICH2 | wx.TE_WORDWRAP,
            size=(-1, 64),
        )
        self.input.SetHint(  # noqa: E501
            "Write a message, or use the Messages menu to attach images for a description. "
            "Enter sends, Shift+Enter adds a new line."
        )
        a11y.label(
            self.input,
            "Message",
            "Type your message. Open the Messages list menu with the Menu key or Shift+F10 and "
            "choose Attach image to add images. With attached images and no text, the model is "
            "asked to describe them. Press Enter or Control+Enter to send; Shift+Enter inserts "
            "a new line.",
            role=wx.ROLE_SYSTEM_TEXT,
            shortcut="Enter",
            value_getter=self.input.GetValue,
        )
        composer.Add(self.input, 1, wx.EXPAND | wx.LEFT, 8)

        buttons = wx.BoxSizer(wx.VERTICAL)
        self.send_button = wx.Button(self, label="&Send")
        a11y.label(
            self.send_button,
            "Send message",
            "Send the message you typed. Shortcut: Enter in the message box, or Alt+S.",
            role=wx.ROLE_SYSTEM_PUSHBUTTON,
            shortcut="Alt+S",
        )
        self.stop_button = wx.Button(self, label="S&top")
        a11y.label(
            self.stop_button,
            "Stop generating or speaking",
            "Stop the current reply or speech. Text already received is kept.",
            role=wx.ROLE_SYSTEM_PUSHBUTTON,
            shortcut="Alt+T",
        )
        self.stop_button.Disable()
        buttons.Add(self.send_button, 0, wx.EXPAND | wx.BOTTOM, 4)
        buttons.Add(self.stop_button, 0, wx.EXPAND)
        composer.Add(buttons, 0, wx.RIGHT | wx.TOP | wx.BOTTOM, 8)
        main.Add(composer, 0, wx.EXPAND)

        self.status = wx.StaticText(self, label="")
        a11y.label(self.status, "Chat status", role=wx.ROLE_SYSTEM_STATICTEXT)
        main.Add(self.status, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)

        self.SetSizer(main)
        self.Layout()

        self.prompt.Bind(wx.EVT_TEXT, self.on_prompt_changed)
        self.messages_list.Bind(wx.EVT_LISTBOX, self.on_message_selected)
        self.messages_list.Bind(wx.EVT_KEY_UP, self.on_message_key_up)
        self.messages_list.Bind(wx.EVT_RIGHT_DOWN, self.on_message_right_click)
        self.messages_list.Bind(wx.EVT_CONTEXT_MENU, self.on_message_context_menu)
        self.input.Bind(wx.EVT_KEY_DOWN, self.on_input_key)
        self.send_button.Bind(wx.EVT_BUTTON, self.on_send)
        self.stop_button.Bind(wx.EVT_BUTTON, self.on_stop)

    def Destroy(self) -> bool:
        self._alive = False
        self._cancel_event.set()
        self._speak_cancel_event.set()
        self._discard_pending_images()
        return super().Destroy()

    # ----------------------------------------------------------------- helpers

    def set_status(self, text: str, error: bool = False) -> None:
        if not self._alive:
            return
        text = (text or "")[:300]
        if hasattr(self, "status"):
            self.status.SetLabel(text)
            self.status.SetForegroundColour(
                wx.Colour(190, 35, 35) if error else wx.Colour(60, 60, 60)
            )
        if self.on_status is not None:
            try:
                self.on_status(text)
            except Exception:  # noqa: BLE001
                pass

    def set_conversation(self, conv_id: int | None) -> None:
        self.conv_id = conv_id
        self._stream_item_index = -1
        self._loading = True
        if conv_id is None:
            self.prompt.SetValue("")
        else:
            conv = self.db.get_conversation(conv_id)
            self.prompt.SetValue(conv["system_prompt"] if conv else "")
        self._loading = False
        self.load_messages()
        self.refresh_capabilities()
        if conv_id is None:
            self.set_status("No conversation selected.")
        else:
            self.set_status("Ready.")

    def load_messages(self, preferred_index: int | None = None) -> None:
        self._messages = self.db.get_messages(self.conv_id) if self.conv_id else []
        try:
            self._attachments_by_message = self.db.get_attachments_map(
                [int(message["id"]) for message in self._messages]
            )
        except Exception:  # noqa: BLE001 - attachments must not break the chat list
            self._attachments_by_message = {}
        try:
            self._image_events = (
                self.db.get_image_events(self.conv_id) if self.conv_id else []
            )
        except Exception:  # noqa: BLE001 - image notes must not break the chat list
            self._image_events = []
        self._rebuild_message_rows(preferred_index)

    def _build_timeline(self) -> list[dict[str, Any]]:
        """Merge messages and image actions into conversation order."""
        entries: list[dict[str, Any]] = []
        for message in self._messages:
            message_id = int(message["id"])
            entries.append(
                {
                    "kind": "message",
                    "message": message,
                    "position": message_id,
                    "order": 0,
                    "sequence": message_id,
                }
            )
        for event in self._image_events:
            # A sent image was attached before the message that carries it, so
            # it stays just above that message. A removal happened after the
            # message at the same position, so it stays below it.
            order = -1 if event["action"] == "sent" else 1
            entries.append(
                {
                    "kind": "image_event",
                    "event": event,
                    "position": int(event["position"]),
                    "order": order,
                    "sequence": int(event["id"]),
                }
            )
        positions = [int(message["id"]) for message in self._messages]
        positions.extend(int(event["position"]) for event in self._image_events)
        insert_at = max(positions) if positions else 0
        for index, item in enumerate(self._pending_images):
            entries.append(
                {
                    "kind": "pending",
                    "item": item,
                    "index": index,
                    "position": insert_at,
                    "order": 2 + index,
                    "sequence": index,
                }
            )
        entries.sort(key=lambda entry: (
            entry["position"], entry["order"], entry["sequence"]
        ))
        return entries

    @staticmethod
    def _entry_key(entry: dict[str, Any]) -> tuple[str, int]:
        kind = entry["kind"]
        if kind == "message":
            return ("message", int(entry["message"]["id"]))
        if kind == "image_event":
            return ("event", int(entry["event"]["id"]))
        if kind == "pending":
            return ("pending", int(entry["index"]))
        return ("unknown", -1)

    @staticmethod
    def _entry_label(entry: dict[str, Any]) -> str:
        kind = entry["kind"]
        if kind == "message":
            message = entry["message"]
            return f"{_list_prefix(message['role'])}{_flat(strip_think(message['content']))}"
        if kind == "image_event":
            event = entry["event"]
            name = _flat(str(event.get("file_name") or "image"), 80)
            verb = "image sent:" if event["action"] == "sent" else "image removed:"
            return f"{verb} {name}"
        item = entry["item"]
        name = _flat(str(item.get("file_name") or "image"), 80)
        size_kb = max(1, int(item["size_bytes"]) // 1024)
        return f"image ready: {name} ({size_kb} KB) - waiting to be sent"

    def _rebuild_message_rows(
        self,
        preferred_index: int | None = None,
        prefer_pending: bool = False,
        pending_preferred_index: int | None = None,
    ) -> None:
        """Rebuild the native list with the conversation timeline."""
        selected = self.messages_list.GetSelection()
        previous = self._timeline[selected] if 0 <= selected < len(self._timeline) else None
        selected_key = self._entry_key(previous) if previous else None
        self._timeline = self._build_timeline()

        self.messages_list.Clear()
        for entry in self._timeline:
            self.messages_list.Append(self._entry_label(entry))

        target = wx.NOT_FOUND
        if prefer_pending and self._pending_images:
            if (
                pending_preferred_index is None
                or not 0 <= pending_preferred_index < len(self._pending_images)
            ):
                pending_preferred_index = len(self._pending_images) - 1
            for index, entry in enumerate(self._timeline):
                if (
                    entry["kind"] == "pending"
                    and int(entry["index"]) == pending_preferred_index
                ):
                    target = index
                    break
        if target == wx.NOT_FOUND and selected_key is not None:
            for index, entry in enumerate(self._timeline):
                if self._entry_key(entry) == selected_key:
                    target = index
                    break
        if target == wx.NOT_FOUND and preferred_index is not None:
            message_target = self._timeline_index_for_message_index(preferred_index)
            if message_target is not None:
                target = message_target
        if target == wx.NOT_FOUND and self._timeline:
            target = len(self._timeline) - 1
        if target != wx.NOT_FOUND:
            self.messages_list.SetSelection(target)
            self._show_detail(target)
        else:
            self.detail.SetValue("")
        self._sync_capability_state()

    def _timeline_index_for_message_index(self, index: int | None) -> int | None:
        if index is None or not 0 <= index < len(self._messages):
            return None
        message_id = int(self._messages[index]["id"])
        for position, entry in enumerate(self._timeline):
            if (
                entry["kind"] == "message"
                and int(entry["message"]["id"]) == message_id
            ):
                return position
        return None

    def _selected_entry(self) -> dict[str, Any] | None:
        index = self.messages_list.GetSelection()
        if 0 <= index < len(self._timeline):
            return self._timeline[index]
        return None

    def _selected_message(self) -> dict[str, Any] | None:
        entry = self._selected_entry()
        return entry["message"] if entry and entry["kind"] == "message" else None

    def _selected_message_index(self) -> int | None:
        message = self._selected_message()
        if message is None:
            return None
        message_id = int(message["id"])
        for index, item in enumerate(self._messages):
            if int(item["id"]) == message_id:
                return index
        return None

    def _selected_pending_index(self) -> int | None:
        entry = self._selected_entry()
        return int(entry["index"]) if entry and entry["kind"] == "pending" else None

    def _selected_event(self) -> dict[str, Any] | None:
        entry = self._selected_entry()
        return entry["event"] if entry and entry["kind"] == "image_event" else None

    def _current_insert_position(self) -> int:
        positions = [int(message["id"]) for message in self._messages]
        positions.extend(int(event["position"]) for event in self._image_events)
        return max(positions) if positions else 0

    @staticmethod
    def _make_capability_key(
        settings: dict[str, str]
    ) -> tuple[str, str, str]:
        return (
            (settings.get("host") or "127.0.0.1").strip(),
            str(settings.get("port") or "11434").strip(),
            (settings.get("model") or "").strip(),
        )

    def _current_capability_key(self) -> tuple[str, str, str]:
        return self._make_capability_key(self.settings_provider())

    def apply_capabilities(self, value: capabilities.ModelCapabilities) -> None:
        """Use a detected capability set for the currently selected model."""
        if not self._alive:
            return
        key = self._current_capability_key()
        if (value.model or "").strip() != key[2]:
            debuglog.write(
                f"chat capabilities ignored model={value.model!r} combo={key[2]!r}"
            )
            return
        self._capabilities = value
        self._capability_key = key
        debuglog.write(
            f"chat capabilities applied model={value.model!r} vision={value.vision}"
        )
        self._sync_capability_state()

    def refresh_capabilities(self, force: bool = False) -> None:
        """Load cached capabilities or probe them without blocking the UI."""
        settings = self.settings_provider()
        key = self._make_capability_key(settings)
        if not key[2]:
            self._capabilities = capabilities.ModelCapabilities.unknown("", "no model")
            self._capability_key = key
            self._sync_capability_state()
            return

        cached = capabilities.cached(key[0], key[1], key[2])
        if cached is not None:
            self._capabilities = cached
            self._capability_key = key
            self._sync_capability_state()
            return

        self._capability_key = key
        self._capabilities = capabilities.ModelCapabilities.unknown(key[2], "checking")
        if key in self._detecting_capabilities and not force:
            return
        self._detecting_capabilities.add(key)
        host, port, model = key

        def work() -> None:
            result = capabilities.detect(host, port, model, force=force)
            self._detecting_capabilities.discard(key)
            if self._alive:
                wx.CallAfter(self.apply_capabilities, result)

        threading.Thread(target=work, daemon=True).start()

    def _sync_capability_state(self) -> None:
        """Keep model capabilities aligned; message actions live in the menu."""
        key = self._current_capability_key()
        if key != self._capability_key:
            self._capability_key = key
            cached = capabilities.cached(key[0], key[1], key[2])
            self._capabilities = cached or capabilities.ModelCapabilities.unknown(
                key[2], "checking"
            )
            if cached is None and key[2]:
                self.refresh_capabilities()

    def _refresh_pending_list(self, preferred_index: int | None = None) -> None:
        """Refresh the pending-image rows inside the conversation list."""
        self._rebuild_message_rows(
            prefer_pending=True, pending_preferred_index=preferred_index
        )

    def _delete_pending_file(self, item: dict[str, Any]) -> None:
        name = str(item.get("stored_name") or "")
        if not name:
            return
        try:
            count = self.db.attachment_reference_count(name)
        except Exception:  # noqa: BLE001 - stale temp files are harmless
            count = 0
        if count == 0:
            try:
                _attachment_path(self.db, name).unlink(missing_ok=True)
            except OSError:
                pass

    def _discard_pending_images(self) -> None:
        for item in self._pending_images:
            self._delete_pending_file(item)
        self._pending_images = []

    def _capability_blocks(self, feature: str) -> bool:
        """True when detection proved that this model lacks a media feature."""
        caps = self._capabilities
        if caps is None or getattr(caps, feature, False):
            return False
        return caps.source not in ("unknown", "checking", "unavailable", "no model")

    def on_attach_image(self, event: wx.CommandEvent | None = None) -> None:
        """Choose image files and hold them for the next message."""
        if self._streaming or not self._alive:
            return
        if self._capability_blocks("vision"):
            self.set_status(
                f"{self._capabilities.model} does not support images.", error=True
            )
            wx.Bell()
            return
        dialog = wx.FileDialog(
            self,
            "Choose image files",
            wildcard=IMAGE_WILDCARD,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST | wx.FD_MULTIPLE,
        )
        if dialog.ShowModal() != wx.ID_OK:
            dialog.Destroy()
            return
        sources = dialog.GetPaths()
        dialog.Destroy()
        if not sources:
            return

        _attachments_dir(self.db).mkdir(parents=True, exist_ok=True)
        added = 0
        for source in sources:
            if len(self._pending_images) >= MAX_PENDING_IMAGES:
                self.set_status(
                    f"At most {MAX_PENDING_IMAGES} images can be sent in one message.",
                    error=True,
                )
                break
            original = Path(source)
            try:
                data = original.read_bytes()
            except OSError as exc:
                debuglog.write(f"attach read failed: {exc}")
                continue
            if len(data) > MAX_IMAGE_BYTES:
                self.set_status(
                    f"{original.name} is too large (limit {MAX_IMAGE_BYTES // 1024 // 1024} MB).",
                    error=True,
                )
                continue
            mime, _ = mimetypes.guess_type(original.name)
            if not mime or not mime.startswith("image/"):
                self.set_status(f"{original.name} is not a recognized image.", error=True)
                continue
            digest = hashlib.sha256(data).hexdigest()
            if any(item["sha256"] == digest for item in self._pending_images):
                continue
            extension = original.suffix.lower() or mimetypes.guess_extension(mime) or ".img"
            if len(extension) > 8 or any(char in extension for char in "/\\"):
                extension = ".img"
            stored_name = f"{digest}{extension}"
            try:
                _attachment_path(self.db, stored_name).write_bytes(data)
            except OSError as exc:
                self.set_status(f"Could not store image: {exc}", error=True)
                continue
            self._pending_images.append(
                {
                    "file_name": original.name,
                    "mime_type": mime,
                    "stored_name": stored_name,
                    "size_bytes": len(data),
                    "sha256": digest,
                    "base64": base64.b64encode(data).decode("ascii"),
                }
            )
            added += 1
        self._refresh_pending_list()
        if added:
            a11y.focus(self.messages_list)
            self.set_status(
                f"Attached {added} image(s). {len(self._pending_images)} ready to send."
            )

    def on_remove_image(self, event: wx.CommandEvent | None = None) -> None:
        index = self._selected_pending_index()
        if index is None:
            self.set_status("Select a pending image to remove first.", error=True)
            wx.Bell()
            return
        item = self._pending_images.pop(index)
        name = str(item.get("file_name") or "image")
        self._delete_pending_file(item)
        if self.conv_id is not None:
            try:
                self.db.add_image_event(
                    self.conv_id, self._current_insert_position(), "removed", name
                )
                self._image_events = self.db.get_image_events(self.conv_id)
            except Exception as exc:  # noqa: BLE001 - losing a note must not lose the image
                debuglog.write(f"image event failed: {exc}")
        next_index = min(index, len(self._pending_images) - 1) if self._pending_images else None
        self._refresh_pending_list(next_index)
        a11y.focus(self.messages_list)
        self.set_status(f"Image removed: {name}.")

    def _current_image_payload(self) -> list[str]:
        return [str(item["base64"]) for item in self._pending_images]

    def _show_detail(self, index: int) -> None:
        if not 0 <= index < len(self._timeline):
            self.detail.SetValue("")
            return
        entry = self._timeline[index]
        if entry["kind"] == "pending":
            item = entry["item"]
            number = int(entry["index"]) + 1
            size_kb = max(1, int(item["size_bytes"]) // 1024)
            self.detail.SetValue(
                f"Image ready {number} of {len(self._pending_images)}\n\n"
                f"{item.get('file_name', 'image')}\n"
                f"{item.get('mime_type', 'image')}, {size_kb} KB\n\n"
                "Waiting for the next message. Use the conversation menu to remove it."
            )
            return
        if entry["kind"] == "image_event":
            event = entry["event"]
            action = "sent" if event["action"] == "sent" else "removed"
            self.detail.SetValue(
                f"Image {action}: {event.get('file_name', 'image')}\n\n"
                f"Recorded at {event.get('created_at', '')}.\n"
                "This row shows where the image entered or left the conversation."
            )
            return
        message = entry["message"]
        visible = strip_think(message["content"])
        prefix = "You  " if message["role"] == "user" else ""
        text = f"{prefix}({message['created_at']})\n\n{visible}"
        attachments = self._attachments_by_message.get(int(message["id"]), [])
        if attachments:
            lines = [
                f"- {item.get('file_name', 'image')} ({item.get('mime_type', 'image')})"
                for item in attachments
            ]
            text += "\n\nImages:\n" + "\n".join(lines)
        self.detail.SetValue(text)

    def _notify(self) -> None:
        if self.on_changed is not None and self.conv_id is not None:
            try:
                self.on_changed(self.conv_id)
            except Exception:
                pass

    # ------------------------------------------------------------------ events

    def on_prompt_changed(self, event: wx.CommandEvent) -> None:
        if self._loading or self.conv_id is None:
            event.Skip()
            return
        self.db.update_system_prompt(self.conv_id, self.prompt.GetValue())
        event.Skip()

    def on_message_selected(self, event: wx.CommandEvent) -> None:
        self._show_detail(event.GetSelection())
        self._sync_capability_state()

    def on_message_key_up(self, event: wx.KeyEvent) -> None:
        if event.GetKeyCode() in (
            wx.WXK_UP, wx.WXK_DOWN, wx.WXK_HOME, wx.WXK_END,
            wx.WXK_PAGEUP, wx.WXK_PAGEDOWN,
        ):
            index = self.messages_list.GetSelection()
            self._show_detail(index)
            pending_index = self._selected_pending_index()
            image_event = self._selected_event()
            message = self._selected_message()
            if pending_index is not None:
                item = self._pending_images[pending_index]
                self.set_status(
                    f"Image ready {pending_index + 1} of {len(self._pending_images)}: "
                    f"{item.get('file_name', 'image')}, waiting for the next message."
                )
            elif image_event is not None:
                entry = self._selected_entry()
                self.set_status(self._entry_label(entry) if entry else "")
            elif message is not None:
                message_index = self._selected_message_index()
                note = _attachment_note(
                    self._attachments_by_message.get(int(message["id"]), [])
                )
                self.set_status(
                    f"Message {(message_index or 0) + 1} of {len(self._messages)}: "
                    f"{_role_name(message['role'])}. {note}"
                    f"{_flat(strip_think(message['content']), 120)}"
                )
            self._sync_capability_state()
        event.Skip()

    def on_message_right_click(self, event: wx.MouseEvent) -> None:
        hit = self.messages_list.HitTest(event.GetPosition())
        index = hit[0] if isinstance(hit, tuple) else hit
        if index != wx.NOT_FOUND:
            self.messages_list.SetSelection(index)
            self._show_detail(index)
        self.show_message_menu(event.GetPosition())

    def on_message_context_menu(self, event: wx.ContextMenuEvent) -> None:
        # Keyboard Menu key / Shift+F10 lands here.
        self.show_message_menu()

    def show_message_menu(self, pos: wx.Point | None = None) -> None:
        if not self._alive:
            return
        menu = wx.Menu()
        attach_item = menu.Append(wx.ID_ANY, "&Attach image...")
        remove_image_item = menu.Append(wx.ID_ANY, "Remove selected &image")
        menu.AppendSeparator()
        speak_item = menu.Append(wx.ID_ANY, "&Speak selected message")
        stop_item = menu.Append(wx.ID_ANY, "S&top speech")
        menu.AppendSeparator()
        copy_item = menu.Append(wx.ID_ANY, "&Copy selected message")
        edit_item = menu.Append(wx.ID_ANY, "&Edit selected message")
        menu.AppendSeparator()
        regenerate_item = menu.Append(wx.ID_ANY, "&Regenerate last answer")
        delete_item = menu.Append(wx.ID_ANY, "Delete selected &message")
        busy = self._streaming or not self._alive
        selected_message = self._selected_message()
        has_text = self._selected_message_text() != ""
        has_selection = selected_message is not None
        has_user_message = (
            selected_message is not None and selected_message["role"] == "user"
        )
        has_answer = bool(
            self._messages and self._messages[-1]["role"] == "assistant"
        )
        attach_item.Enable(not busy and self._capabilities.vision)
        remove_image_item.Enable(not busy and self._selected_pending_index() is not None)
        speak_item.Enable(not self._speaking and has_text)
        stop_item.Enable(self._speaking)
        copy_item.Enable(has_text)
        edit_item.Enable(not busy and has_user_message)
        regenerate_item.Enable(not busy and has_answer)
        delete_item.Enable(not busy and has_selection)
        self.Bind(wx.EVT_MENU, self.on_attach_image, attach_item)
        self.Bind(wx.EVT_MENU, self.on_remove_image, remove_image_item)
        self.Bind(wx.EVT_MENU, self.on_speak, speak_item)
        self.Bind(wx.EVT_MENU, self.on_stop_speech, stop_item)
        self.Bind(wx.EVT_MENU, self.on_copy_message, copy_item)
        self.Bind(wx.EVT_MENU, self.on_edit_message, edit_item)
        self.Bind(wx.EVT_MENU, self.on_regenerate, regenerate_item)
        self.Bind(wx.EVT_MENU, self.on_delete_message, delete_item)
        self.PopupMenu(menu, pos or wx.Point(10, 10))
        menu.Destroy()

    def _selected_message_text(self) -> str:
        """Full visible text of the selected message, without prefixes/tags."""
        message = self._selected_message()
        if message is None:
            return ""
        return strip_think(message["content"]).strip()

    def on_copy_message(self, event: wx.CommandEvent | None = None) -> None:
        """Copy the selected message to the system clipboard."""
        text = self._selected_message_text()
        if not text:
            self.set_status("Select a message with text to copy first.", error=True)
            wx.Bell()
            return
        if not wx.TheClipboard.Open():
            self.set_status("Could not open the clipboard.", error=True)
            wx.Bell()
            return
        try:
            wx.TheClipboard.Clear()
            wx.TheClipboard.SetData(wx.TextDataObject(text))
            wx.TheClipboard.Flush()
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"Could not copy message: {exc}", error=True)
        else:
            self.set_status("Message copied to clipboard.")
        finally:
            wx.TheClipboard.Close()

    def on_edit_message(self, event: wx.CommandEvent | None = None) -> None:
        """Edit the selected user message and refresh the answer that used it."""
        if self._streaming or not self._alive:
            return
        message = self._selected_message()
        index = self._selected_message_index()
        if message is None or index is None or message["role"] != "user":
            self.set_status("Select one of your messages to edit first.", error=True)
            wx.Bell()
            return

        dialog = wx.TextEntryDialog(
            self,
            "Edit your message:",
            "Edit message",
            message["content"],
            style=wx.TE_MULTILINE | wx.OK | wx.CANCEL,
        )
        dialog.SetSize((640, 320))
        try:
            if dialog.ShowModal() != wx.ID_OK:
                return
            text = dialog.GetValue().strip()
        finally:
            dialog.Destroy()

        if not text:
            self.set_status("A message cannot be empty.", error=True)
            wx.Bell()
            return
        if text == message["content"].strip():
            return

        result = self.db.update_message(int(message["id"]), text)
        if result is None:
            self.set_status("Could not update the message.", error=True)
            wx.Bell()
            return

        conv_id = int(result["conversation_id"])
        first_user_index = next(
            (
                offset
                for offset, item in enumerate(self._messages)
                if item["role"] == "user"
            ),
            None,
        )
        if index == first_user_index:
            conv = self.db.get_conversation(conv_id)
            if conv and conv["auto_title"]:
                self.db.update_title(
                    conv_id, _flat(text, 48) or "New chat", auto_title=True
                )

        regenerate = (
            index == len(self._messages) - 2
            and self._messages[-1]["role"] == "assistant"
        )
        debuglog.write(
            f"message edited id={message['id']} conv={conv_id} "
            f"regenerate={regenerate}"
        )
        self.load_messages(preferred_index=index)
        self._notify()
        if regenerate:
            self.set_status("Message edited. Regenerating the last answer...")
            self.on_regenerate()
        else:
            self.set_status("Message edited.")

    def on_delete_message(self, event: wx.CommandEvent | None = None) -> None:
        """Delete the highlighted message from the chat and SQLite."""
        if self._streaming or not self._alive:
            return
        message = self._selected_message()
        index = self._selected_message_index()
        if message is None or index is None:
            self.set_status("Select a saved message to delete first.", error=True)
            wx.Bell()
            return

        preview = _flat(strip_think(message["content"]), 100) or "(empty message)"
        answer = wx.MessageBox(
            f"Delete this {_role_name(message['role']).lower()} message?\n\n{preview}",
            "Delete message",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION,
        )
        if answer != wx.YES:
            return
        if not self.db.delete_message(int(message["id"])):
            self.set_status("Could not delete the message.", error=True)
            wx.Bell()
            return

        debuglog.write(f"message deleted id={message['id']} conv={self.conv_id}")
        remaining = max(0, len(self._messages) - 1)
        preferred = min(index, remaining - 1) if remaining else None
        self.load_messages(preferred)
        self._notify()
        self.set_status("Message deleted.")

    def on_regenerate(self, event: wx.CommandEvent | None = None) -> None:
        """Delete the last answer and generate it again from its question."""
        if self._streaming or not self._alive or self.conv_id is None:
            return
        settings = self.settings_provider()
        model = (settings.get("model") or "").strip()
        if not model:
            self.set_status("Choose a model in the Settings tab first.", error=True)
            wx.Bell()
            return

        messages = self.db.get_messages(self.conv_id)
        if not messages or messages[-1]["role"] != "assistant":
            self.set_status("The last message is not an answer to regenerate.", error=True)
            wx.Bell()
            return
        answer = messages[-1]
        question = next(
            (item for item in reversed(messages[:-1]) if item["role"] == "user"), None
        )
        if question is None:
            self.set_status("No question found for that answer.", error=True)
            wx.Bell()
            return
        if not self.db.delete_message(int(answer["id"])):
            self.set_status("Could not remove the old answer.", error=True)
            wx.Bell()
            return

        question_id = int(question["id"])
        question_images = memory.image_payloads(self.db, [question_id]).get(question_id, [])
        debuglog.write(
            f"regenerate conv={self.conv_id} old_answer_id={answer['id']} "
            f"question_id={question_id} images={len(question_images)}"
        )
        self._notify()
        self.load_messages()
        self._start_reply(
            self.conv_id,
            str(question["content"]),
            question_id,
            settings,
            status_text="Regenerating answer...",
            current_images=question_images,
            current_message_id=question_id,
        )

    def on_stop_speech(self, event: wx.CommandEvent | None = None) -> None:
        """Cancel the streaming speech worker from the messages context menu."""
        if not self._speaking:
            return
        self._speak_cancel_event.set()
        self.set_status("Stopping speech...")

    def on_input_key(self, event: wx.KeyEvent) -> None:
        code = event.GetKeyCode()
        if code in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER) and not event.ShiftDown():
            self.on_send(None)
            return
        event.Skip()

    def on_stop(self, event: wx.CommandEvent | None = None) -> None:
        if self._streaming:
            self._cancel_event.set()
            self.set_status("Stopping after the next token...")
        if self._speaking:
            self._speak_cancel_event.set()
            self.set_status("Stopping speech...")

    def on_speak(self, event: wx.CommandEvent | None = None) -> None:
        """Speak the selected message with the bundled offline Phonon model."""
        if self._speaking:
            self.set_status("Already speaking a message.")
            return
        text = self._selected_message_text()
        if not text:
            self.set_status(
                "Select a message with text to speak first.", error=True
            )
            wx.Bell()
            return

        self._start_speech(text, self.settings_provider())

    def _start_speech(self, text: str, settings: dict[str, str]) -> bool:
        """Start the offline speech worker; return False when it cannot run."""
        if self._speaking or not (text or "").strip():
            return False
        lang = speech.language_code(settings.get("ptts_language"))
        voice = (
            (settings.get("ptts_voice") or speech.DEFAULT_VOICE).strip()
            or speech.DEFAULT_VOICE
        )
        rate = speech.rate_percent(settings.get("ptts_rate", "0"))

        self._speak_cancel_event.clear()
        self._speaking = True
        self.stop_button.Enable()
        self.set_status(f"Preparing offline speech with {voice}...")
        threading.Thread(
            target=self._run_speak_worker,
            args=(text, voice, rate, lang),
            daemon=True,
        ).start()
        return True

    def _on_speak_started(self) -> None:
        """Called from the playback thread when audio first reaches the device."""
        if self._alive and self._speaking:
            wx.CallAfter(self.set_status, "Speaking...")

    def _run_speak_worker(self, text: str, voice: str, rate: int, lang: str) -> None:
        error: str | None = None
        try:
            speech.play_stream(
                text,
                voice,
                rate,
                lang=lang,
                cancel_event=self._speak_cancel_event,
                on_start=self._on_speak_started,
            )
        except Exception as exc:  # noqa: BLE001
            error = str(exc) or exc.__class__.__name__
        if self._alive:
            wx.CallAfter(self._on_speak_done, error)

    def _on_speak_done(self, error: str | None) -> None:
        self._speaking = False
        if not self._streaming:
            self.stop_button.Disable()
        if error:
            self.set_status(f"Speech error: {error}", error=True)
        elif self._speak_cancel_event.is_set():
            self.set_status("Speech stopped.")
        else:
            self.set_status("Speech finished.")

    def on_send(self, event: wx.CommandEvent | None = None) -> None:
        if self._streaming or not self._alive:
            return

        text = self.input.GetValue().strip()
        images = self._current_image_payload()
        if not text and not images:
            self.set_status("Write a message or attach an image first.", error=True)
            return

        settings = self.settings_provider()
        model = (settings.get("model") or "").strip()
        if not model:
            self.set_status("Choose a model in the Settings tab first.", error=True)
            wx.Bell()
            return

        self._send_now(text, images, settings)

    def _send_now(
        self, text: str, images: list[str], settings: dict[str, str]
    ) -> None:
        """Save one user message and start its reply."""
        if not text:
            text = DEFAULT_IMAGE_PROMPT
        if self.conv_id is None:
            self.conv_id = self.db.create_conversation(system_prompt=self.prompt.GetValue())
            self._notify()

        conv_id = self.conv_id
        conv = self.db.get_conversation(conv_id)
        if conv and conv["auto_title"] and not self.db.has_user_message(conv_id):
            title = _flat(text, 48) or "New chat"
            self.db.update_title(conv_id, title, auto_title=True)
            self._notify()

        user_message_id = self.db.add_message(conv_id, "user", text)
        if images:
            names = [
                str(item.get("file_name") or "image") for item in self._pending_images
            ]
            try:
                self.db.add_attachments(user_message_id, self._pending_images)
                self.db.add_image_events(conv_id, user_message_id, "sent", names)
            except Exception as exc:  # noqa: BLE001 - never lose the images silently
                self.db.delete_message(user_message_id)
                self.set_status(f"Could not save images: {exc}", error=True)
                wx.Bell()
                self.load_messages()
                self._notify()
                return
            self._pending_images = []

        self.input.SetValue("")
        self.load_messages()
        self._notify()
        a11y.focus(self.input)

        self._start_reply(conv_id, text, user_message_id, settings, current_images=images)

    def _start_reply(
        self,
        conv_id: int,
        text: str,
        user_message_id: int,
        settings: dict[str, str],
        status_text: str | None = None,
        current_images: list[str] | None = None,
        current_message_id: int | None = None,
    ) -> None:
        """Build the bounded context and start one streaming chat worker."""
        model = (settings.get("model") or "").strip()
        if not model:
            self.set_status("Choose a model in the Settings tab first.", error=True)
            wx.Bell()
            return
        if self._streaming or not self._alive:
            return
        if current_message_id is None:
            current_message_id = user_message_id

        # Snapshot everything the worker needs; it must not touch wx widgets.
        options = {
            "temperature": _as_float(settings.get("temperature"), 0.8),
            "num_predict": _as_int(settings.get("max_tokens"), 512, minimum=1),
            "num_ctx": _as_int(settings.get("context"), 4096, minimum=512),
        }
        keep_alive = (settings.get("keep_alive") or "5m").strip()
        if keep_alive == "-1":
            keep_alive = -1
        client = OllamaClient(settings.get("host", "127.0.0.1"), settings.get("port", 11434))
        payload_messages = memory.build_context(
            self.db,
            conv_id,
            text,
            settings,
            num_ctx=options["num_ctx"],
            max_tokens=options["num_predict"],
            current_message_id=current_message_id,
            current_images=current_images,
        )

        self._cancel_event.clear()
        self._streaming = True
        self._stream_item_index = -1
        self.send_button.Disable()
        self.stop_button.Enable()
        self.set_status(status_text or f"Waiting for {model}...")

        self._worker = threading.Thread(
            target=self._run_worker,
            args=(client, model, payload_messages, options, keep_alive, conv_id, settings),
            daemon=True,
        )
        self._worker.start()
        debuglog.write(
            f"chat worker started conv={conv_id} model={model!r} "
            f"input_chars={len(text)} images={len(current_images or [])} "
            f"think={_as_bool(settings.get('think'), False)}"
        )

    def _run_worker(
        self,
        client: OllamaClient,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any],
        keep_alive: str | int,
        conv_id: int,
        settings: dict[str, str],
    ) -> None:
        raw_parts: list[str] = []
        error: str | None = None
        thinking_reported = False
        last_visible = ""
        thinking_enabled = _as_bool(settings.get("think"), False)
        # Wait for the startup preload, but never forever: a failed preload also
        # sets the event, and the user can stop the wait. A cold model load can
        # take minutes with a large context, so wait in slices and keep the UI
        # informed instead of letting a 120 s socket timeout fire first. This
        # happens before sampler probing so the probe never triggers the load.
        if self._ready_event is not None and not self._ready_event.is_set():
            if self._alive:
                wx.CallAfter(self.set_status, f"Loading {model}...")
            deadline = time.monotonic() + MODEL_LOAD_TIMEOUT
            while not self._ready_event.is_set():
                if not self._alive or self._cancel_event.is_set():
                    if self._alive:
                        wx.CallAfter(self._on_done_ui, conv_id, "", "Stopped.")
                    return
                if time.monotonic() >= deadline:
                    break
                self._ready_event.wait(0.25)
            debuglog.write(f"preload wait finished ready={self._ready_event.is_set()}")
        # Sampler overrides are verified against the server in this worker
        # thread, never on the UI thread. If the probe cannot run, no override
        # is sent and the model's own values remain in effect.
        if sampling.has_overrides(settings):
            support = sampling.cached_support(client.host, client.port, model)
            if support is None:
                try:
                    support = sampling.probe_support(
                        client.host, client.port, model,
                        context=options.get("num_ctx"),
                    )
                except Exception as exc:  # noqa: BLE001 - chat must still run
                    debuglog.write(f"sampling probe failed: {str(exc)[:200]}")
                    support = None
            options = dict(options)
            options.update(
                sampling.normalize_options(settings, support or frozenset())
            )
            debuglog.write(
                f"chat samplers model={model!r} "
                f"keys={','.join(sorted(set(options) & sampling.ALLOWED)) or 'none'}"
            )
        for attempt in (1, 2):
            debuglog.write(f"chat attempt {attempt} starting")
            try:
                for chunk in client.chat_stream(
                    model, messages, options, self._cancel_event,
                    keep_alive=keep_alive, think=thinking_enabled,
                    timeout=MODEL_LOAD_TIMEOUT if attempt == 1 else None,
                ):
                    if not self._alive:
                        return
                    raw_parts.append(chunk)
                    visible = strip_think("".join(raw_parts))
                    if visible != last_visible:
                        last_visible = visible
                        if visible:
                            wx.CallAfter(self._on_chunk_ui, conv_id, visible)
                        elif not thinking_reported and self._alive:
                            thinking_reported = True
                            wx.CallAfter(self.set_status, f"{model} is thinking...")
                error = None
                debuglog.write(f"chat attempt {attempt} done chunks={len(raw_parts)}")
                break
            except Exception as exc:  # noqa: BLE001 - show any failure to the user
                error = str(exc) or exc.__class__.__name__
                debuglog.write(f"chat attempt {attempt} error: {error[:200]}")
                timed_out = isinstance(exc, OllamaError) and error.startswith("Timed out")
                retry = (
                    timed_out and not raw_parts and attempt == 1
                    and self._alive and not self._cancel_event.is_set()
                )
                if not retry:
                    break

        full_text = strip_think("".join(raw_parts))
        if not full_text and error is None and not self._cancel_event.is_set():
            error = (
                "Only reasoning was returned. Increase Max tokens in Settings, "
                "or turn off Model thinking if it is enabled."
            )
        saved_reply = False
        if full_text:
            try:
                if self.db.conversation_exists(conv_id):
                    self.db.add_message(conv_id, "assistant", full_text)
                    saved_reply = True
            except Exception as exc:  # noqa: BLE001
                error = f"Could not save reply: {exc}"

        # Compress older messages off the UI thread; the user is not blocked.
        if saved_reply and self._alive and not self._cancel_event.is_set():
            summary_client = OllamaClient(
                settings.get("host", "127.0.0.1"), settings.get("port", 11434)
            )
            threading.Thread(
                target=memory.maybe_summarize,
                args=(
                    self.db, summary_client, model, settings, keep_alive, conv_id,
                    self._cancel_event,
                ),
                daemon=True,
            ).start()

        debuglog.write(
            f"chat result conv={conv_id} visible_chars={len(full_text)} "
            f"saved={saved_reply} error={error[:120] if error else 'none'}"
        )
        if self._alive:
            wx.CallAfter(self._on_done_ui, conv_id, full_text, error)

    def _on_chunk_ui(self, conv_id: int, text: str) -> None:
        if not self._alive or conv_id != self.conv_id:
            return
        if self._stream_item_index < 0:
            self._stream_item_index = self.messages_list.Append(_flat(text))
        else:
            self.messages_list.SetString(self._stream_item_index, _flat(text))
        self.messages_list.SetSelection(self._stream_item_index)
        self.detail.SetValue(f"(streaming...)\n\n{text}")
        self.set_status("Generating...")

    def _on_done_ui(self, conv_id: int, full_text: str, error: str | None) -> None:
        if not self._alive:
            return
        debuglog.write("chat UI finalize called")
        self._streaming = False
        self._stream_item_index = -1
        self.send_button.Enable()
        if not self._speaking:
            self.stop_button.Disable()

        if conv_id == self.conv_id:
            self.load_messages()
        else:
            self._sync_capability_state()
        self._notify()

        if self._cancel_event.is_set():
            self.set_status("Stopped.")
        elif error:
            lowered = error.lower()
            if "failed to load clip model" in lowered or "unknown projector type" in lowered:
                hint = (
                    "The selected chat model's media projector is unsupported by this "
                    "xollama engine. Choose another model or update xollama."
                )
                self.set_status(f"Error: {hint} {error}"[:300], error=True)
            elif "timed out" in lowered:
                hint = (
                    "the model may still be loading. Wait a moment and send again, "
                    "or lower Context size in Settings."
                )
                self.set_status(f"Error: {error}. Hint: {hint}"[:300], error=True)
            else:
                self.set_status(f"Error: {error}"[:300], error=True)
        elif not full_text:
            self.set_status("No text was returned.")
        else:
            self.set_status("Done.")
            if conv_id == self.conv_id:
                settings = self.settings_provider()
                if _as_bool(settings.get("auto_speak"), False):
                    self._start_speech(full_text, settings)


def _as_bool(value: Any, default: bool = False) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if text in {"0", "false", "no", "off"}:
        return False
    if text in {"1", "true", "yes", "on"}:
        return True
    return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(float(value)))
    except (TypeError, ValueError):
        return default
