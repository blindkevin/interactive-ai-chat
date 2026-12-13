"""Minimal client for the Ollama/xollama REST API (port 11434 by default)."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterator
from urllib import error, request


# Normal request timeout (seconds). Model loading is separate: a large model
# with a big context window can take several minutes to become resident, and
# the server sends no response bytes until that finishes.
DEFAULT_TIMEOUT = 120.0
MODEL_LOAD_TIMEOUT = 900.0


class OllamaError(Exception):
    """Friendly error raised for connection/API failures."""


def normalize_host(host: str) -> str:
    """Turn 'http://127.0.0.1:11434/' or 'localhost' into '127.0.0.1'."""
    value = (host or "").strip()
    value = re.sub(r"^https?://", "", value, flags=re.IGNORECASE)
    value = value.split("/", 1)[0]
    if value.startswith("["):  # IPv6 literal, e.g. [::1]:11434
        end = value.find("]")
        if end != -1:
            return value[: end + 1]
    if ":" in value:
        value = value.rsplit(":", 1)[0]
    return value or "127.0.0.1"


class OllamaClient:
    def __init__(self, host: str = "127.0.0.1", port: int | str = 11434, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.host = normalize_host(host)
        try:
            self.port = int(port)
        except (TypeError, ValueError):
            self.port = 11434
        self.timeout = timeout

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _get_json(self, path: str, timeout: float | None = None) -> dict[str, Any]:
        req = request.Request(self._url(path), headers={"Accept": "application/json"})
        try:
            with request.urlopen(req, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8", errors="replace"))
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"HTTP {exc.code}: {body}") from exc
        except error.URLError as exc:
            raise OllamaError(f"Cannot reach the server at {self.base_url} ({exc.reason})") from exc
        except TimeoutError as exc:
            raise OllamaError(f"Timed out contacting {self.base_url}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON from server: {exc}") from exc
        except OSError as exc:
            raise OllamaError(str(exc)) from exc

    def _post_json(
        self, path: str, payload: dict[str, Any], timeout: float | None = None
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self._url(path),
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout or self.timeout) as response:
                return json.loads(response.read().decode("utf-8", errors="replace"))
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise OllamaError(f"Cannot reach the server at {self.base_url} ({exc.reason})") from exc
        except TimeoutError as exc:
            raise OllamaError(f"Timed out contacting {self.base_url}") from exc
        except json.JSONDecodeError as exc:
            raise OllamaError(f"Invalid JSON from server: {exc}") from exc
        except OSError as exc:
            raise OllamaError(str(exc)) from exc

    def get_version(self) -> str:
        data = self._get_json("/api/version")
        return str(data.get("version", "unknown"))

    def list_models(self) -> list[str]:
        data = self._get_json("/api/tags")
        names = [str(item.get("name", "")) for item in data.get("models", [])]
        return sorted(name for name in names if name)

    def list_model_infos(self) -> list[dict[str, Any]]:
        data = self._get_json("/api/tags")
        return [item for item in data.get("models", []) if isinstance(item, dict)]

    def show_model(self, model: str) -> dict[str, Any]:
        return self._post_json("/api/show", {"model": model})

    def loaded_models(self) -> list[str]:
        """Names currently resident in the server (GET /api/ps)."""
        data = self._get_json("/api/ps")
        names = [
            str(item.get("name", "")) for item in data.get("models", [])
            if isinstance(item, dict) and item.get("name")
        ]
        return names

    def loaded_context_length(self, model: str) -> int | None:
        """Context size the resident model was loaded with, or None.

        Ollama/xollama only reloads a model when a load-time option such as
        ``num_ctx`` differs from the resident one. Knowing the resident context
        lets callers warm the model with the exact options chat will send.
        """
        wanted = (model or "").strip()
        data = self._get_json("/api/ps")
        for item in data.get("models", []):
            if not isinstance(item, dict):
                continue
            names = {str(item.get("name") or ""), str(item.get("model") or "")}
            if wanted not in names:
                continue
            value = item.get("context_length")
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None
        return None

    def _empty_generate(
        self,
        model: str,
        keep_alive: str | int | None,
        options: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> None:
        payload: dict[str, Any] = {"model": model, "prompt": ""}
        if options:
            payload["options"] = options
        if keep_alive is not None and keep_alive != "":
            payload["keep_alive"] = keep_alive
        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self._url("/api/generate"),
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=timeout or MODEL_LOAD_TIMEOUT) as response:
                response.read()
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"HTTP {exc.code}: {detail}") from exc
        except error.URLError as exc:
            raise OllamaError(f"Cannot reach the server at {self.base_url} ({exc.reason})") from exc
        except TimeoutError as exc:
            raise OllamaError(f"Timed out while loading {model}") from exc
        except OSError as exc:
            raise OllamaError(str(exc)) from exc

    def probe_option_support(
        self,
        model: str,
        option: str,
        timeout: float | None = None,
        context: int | None = None,
    ) -> bool:
        """Report whether this server recognises ``option`` as a chat option.

        A minimal one-token request is sent: a recognised numeric option rejects
        the deliberately wrong string type with
        ``option "name" must be of type``; an unknown option is silently ignored
        and the request succeeds. No user conversation is involved. ``context``
        is passed as ``num_ctx`` so the probe never reloads a model that is
        already resident with the chat's context size.
        """
        options: dict[str, Any] = {option: "probe", "num_predict": 1}
        if context is not None:
            options["num_ctx"] = context
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": "."}],
            "stream": False,
            "options": options,
            "think": False,
        }
        try:
            self._post_json("/api/chat", payload, timeout=timeout or self.timeout)
            return False
        except OllamaError as exc:
            text = str(exc).lower()
            if option.lower() in text and "type" in text:
                return True
            raise

    def preload(
        self,
        model: str,
        keep_alive: str | int | None = None,
        options: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> None:
        """Load a model into memory with an empty /api/generate request.

        ``options`` must include every load-time option the chat request will
        send (notably ``num_ctx``). Otherwise the server loads the model a
        second time when the first chat request arrives, and that reload can
        take minutes.
        """
        self._empty_generate(model, keep_alive, options=options, timeout=timeout)

    def unload(self, model: str) -> None:
        """Free a model's memory with keep_alive=0."""
        self._empty_generate(model, 0)

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any] | None = None,
        cancel_event: Any | None = None,
        on_chunk: Callable[[str], None] | None = None,
        keep_alive: str | int | None = None,
        think: bool | str | None = False,
        timeout: float | None = None,
    ) -> Iterator[str]:
        """Yield assistant text chunks from POST /api/chat (stream=true).

        ``think=False`` is the HTTP equivalent of the REPL's ``/set nothink``.
        It keeps reasoning models from spending the whole ``num_predict``
        budget inside ``<think>`` and leaving no answer to display. The setting
        can be enabled from the Settings tab; reasoning is still ignored here.

        Messages may include an ``images`` list of base64-encoded image data;
        it is passed through to vision-capable models. Only ``message.content``
        is yielded. Some models return reasoning in a separate ``message.thinking``
        field; that field is deliberately never yielded, displayed, saved, or spoken.
        """
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if think is not None:
            payload["think"] = think
        if options:
            payload["options"] = options
        if keep_alive is not None and keep_alive != "":
            payload["keep_alive"] = keep_alive

        body = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self._url("/api/chat"),
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=timeout or self.timeout) as response:
                for raw_line in response:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(data, dict) and "error" in data:
                        raise OllamaError(str(data["error"]))
                    content = ""
                    if isinstance(data, dict):
                        message = data.get("message") or {}
                        if isinstance(message, dict):
                            # message.thinking is reasoning, never an answer.
                            content = str(message.get("content") or "")
                    if content:
                        if on_chunk is not None:
                            on_chunk(content)
                        yield content
                    if isinstance(data, dict) and data.get("done"):
                        break
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            raise OllamaError(f"HTTP {exc.code}: {body}") from exc
        except error.URLError as exc:
            raise OllamaError(f"Cannot reach the server at {self.base_url} ({exc.reason})") from exc
        except TimeoutError as exc:
            raise OllamaError(f"Timed out while waiting for {model}") from exc
        except OSError as exc:
            raise OllamaError(str(exc)) from exc
