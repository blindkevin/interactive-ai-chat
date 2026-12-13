"""Interactive AI Chat: wxPython UI for a local xollama/Ollama chat."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable

import wx

import a11y
import capabilities
import debuglog
import sampling
import speech
from chat_panel import ChatPanel
from config import SettingsStore
from db import Database
from ollama_client import MODEL_LOAD_TIMEOUT, OllamaClient


def _safe_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(float(value))))
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float, low: float, high: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default


def _safe_bool(value: Any, default: bool = True) -> bool:
    text = str(value if value is not None else "").strip().lower()
    if text in {"0", "false", "no", "off"}:
        return False
    if text in {"1", "true", "yes", "on"}:
        return True
    return default


KEEP_ALIVE_OPTIONS: tuple[tuple[str, str], ...] = (
    ("5 minutes (default)", "5m"),
    ("30 minutes", "30m"),
    ("1 hour", "1h"),
    ("Always", "-1"),
)


# --------------------------------------------------------------------------- settings


class SettingsPanel(wx.ScrolledWindow):
    def __init__(
        self,
        parent: wx.Window,
        store: SettingsStore,
        on_capabilities: Callable[[capabilities.ModelCapabilities], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.store = store
        self.on_capabilities = on_capabilities
        self._loading = True
        self._capability_thread: threading.Thread | None = None
        self._capability_generation = 0
        self._sampling_thread: threading.Thread | None = None
        self._sampling_generation = 0
        self._sample_controls: dict[str, wx.SpinCtrlDouble | wx.SpinCtrl | wx.CheckBox] = {}
        self._sample_checks: dict[str, wx.CheckBox] = {}
        self._sample_status: wx.StaticText | None = None
        self._sample_model = ""

        root = wx.BoxSizer(wx.VERTICAL)
        header = wx.StaticText(self, label="Ollama/xollama connection & generation settings")
        header.SetFont(wx.Font(12, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        a11y.label(header, "Connection and generation settings", role=wx.ROLE_SYSTEM_STATICTEXT)
        root.Add(header, 0, wx.ALL, 12)

        def field_label(text: str, name: str, description: str) -> wx.StaticText:
            static = wx.StaticText(self, label=text)
            a11y.label(static, name, description, role=wx.ROLE_SYSTEM_STATICTEXT)
            return static

        def hint_label(text: str, name: str) -> wx.StaticText:
            static = wx.StaticText(self, label=text)
            static.SetForegroundColour(wx.Colour(90, 90, 90))
            a11y.label(static, name, text, role=wx.ROLE_SYSTEM_STATICTEXT)
            return static

        host_hint = "Where the server runs."
        port_hint = "11434 is the normal Ollama port."
        model_hint = "The model that writes the replies."
        temp_hint = "0 = focused/predictable, 2 = random/creative."
        tokens_hint = "Reply length limit. Low cuts answers short."
        context_hint = "Chat remembered. Bigger uses more memory."

        grid = wx.FlexGridSizer(rows=0, cols=3, vgap=8, hgap=10)
        grid.AddGrowableCol(1, 1)

        grid.Add(
            field_label("Host", "Host", "Hostname or IP address of the Ollama/xollama server."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.host = wx.TextCtrl(self)
        a11y.label(
            self.host, "Host",
            "Hostname or IP address of the server, for example 127.0.0.1. Where the server runs.",
            role=wx.ROLE_SYSTEM_TEXT, value_getter=self.host.GetValue,
        )
        grid.Add(self.host, 0, wx.EXPAND)
        grid.Add(hint_label(host_hint, "Host explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label("Port (Ollama default: 11434)", "Port", "Server port. Ollama uses 11434."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.port = wx.SpinCtrl(self, min=1, max=65535, initial=11434)
        a11y.label(
            self.port, "Port", "Server port. 11434 is the normal Ollama port.",
            role=wx.ROLE_SYSTEM_SPINBUTTON, value_getter=lambda: str(self.port.GetValue()),
        )
        grid.Add(self.port, 0, wx.EXPAND)
        grid.Add(hint_label(port_hint, "Port explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label("Model", "Model", "Installed model used for replies."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.model = wx.ComboBox(self, style=wx.CB_READONLY)
        a11y.label(
            self.model, "Model", "Choose an installed model. This is the model that writes the replies.",
            role=wx.ROLE_SYSTEM_COMBOBOX, value_getter=self.model.GetValue,
        )
        grid.Add(self.model, 0, wx.EXPAND)
        grid.Add(hint_label(model_hint, "Model explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label(
                "Model capabilities", "Model capabilities",
                "Media features detected for the selected model.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.capabilities_label = wx.StaticText(self, label="Not checked yet.")
        a11y.label(
            self.capabilities_label,
            "Model capabilities",
            "Detected from the server or the hidden ollama/xollama show command. "
            "Image controls are enabled only for models that support vision. "
            "Speech voices are informational; messages are spoken with the bundled "
            "offline Phonon voice.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
            value_getter=self.capabilities_label.GetLabel,
        )
        grid.Add(self.capabilities_label, 0, wx.EXPAND)
        grid.Add((0, 0))

        grid.Add(
            field_label("Temperature", "Temperature", "Higher values make replies more random."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.temperature = wx.SpinCtrlDouble(self, min=0.0, max=2.0, initial=0.8, inc=0.05)
        self.temperature.SetDigits(2)
        a11y.label(
            self.temperature, "Temperature",
            "0 = focused/predictable, 1 = balanced, 2 = random/creative.",
            role=wx.ROLE_SYSTEM_SPINBUTTON, value_getter=lambda: f"{self.temperature.GetValue():.2f}",
        )
        grid.Add(self.temperature, 0, wx.EXPAND)
        grid.Add(hint_label(temp_hint, "Temperature explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label("Max tokens (num_predict)", "Max tokens", "Maximum number of tokens in a reply."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.max_tokens = wx.SpinCtrl(self, min=1, max=65536, initial=512)
        a11y.label(
            self.max_tokens, "Max tokens",
            "Maximum tokens generated for one reply. Low cuts answers short; high takes longer.",
            role=wx.ROLE_SYSTEM_SPINBUTTON, value_getter=lambda: str(self.max_tokens.GetValue()),
        )
        grid.Add(self.max_tokens, 0, wx.EXPAND)
        grid.Add(hint_label(tokens_hint, "Max tokens explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label("Context size (num_ctx)", "Context size", "Size of the model context window in tokens."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.context = wx.SpinCtrl(self, min=512, max=262144, initial=4096)
        a11y.label(
            self.context, "Context size",
            "How much chat the model can use at once. Bigger uses more memory.",
            role=wx.ROLE_SYSTEM_SPINBUTTON, value_getter=lambda: str(self.context.GetValue()),
        )
        grid.Add(self.context, 0, wx.EXPAND)
        grid.Add(hint_label(context_hint, "Context size explanation"), 0, wx.ALIGN_CENTER_VERTICAL)

        grid.Add(
            field_label(
                "Keep chat model loaded", "Keep chat model loaded",
                "How long the chat model stays in memory after a reply.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.keep_alive = wx.ComboBox(self, style=wx.CB_READONLY)
        self.keep_alive.AppendItems([label for label, _ in KEEP_ALIVE_OPTIONS])
        a11y.label(
            self.keep_alive, "Keep chat model loaded",
            "Always avoids the reload delay between messages but uses the most memory. "
            "The default keeps the model for 5 minutes.",
            role=wx.ROLE_SYSTEM_COMBOBOX, value_getter=self.keep_alive.GetValue,
        )
        grid.Add(self.keep_alive, 0, wx.EXPAND)
        grid.Add(
            hint_label("Always avoids reloads, uses more memory.", "Keep model explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label(
                "Model thinking", "Model thinking",
                "Allow the model to reason before it writes the answer.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.think = wx.CheckBox(self, label="Let the model think before answering")
        a11y.label(
            self.think, "Model thinking",
            "When checked, requests send think=true so the model may reason first. "
            "Reasoning in message.thinking or <think> tags is never displayed, saved, or spoken; "
            "only the final answer is used.",
            role=wx.ROLE_SYSTEM_CHECKBUTTON,
            value_getter=lambda: "on" if self.think.GetValue() else "off",
        )
        grid.Add(self.think, 0, wx.EXPAND)
        grid.Add(
            hint_label("Reasoning stays hidden; only answers are shown.", "Model thinking explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        sampling_header = wx.StaticText(self, label="Model behavior (sampling)")
        sampling_header.SetFont(wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        a11y.label(sampling_header, "Model behavior sampling settings", role=wx.ROLE_SYSTEM_STATICTEXT)
        grid.Add(sampling_header, 0, wx.TOP)
        grid.Add((0, 0))
        grid.Add((0, 0))

        self._sample_status = wx.StaticText(self, label=sampling.support_summary(None))
        a11y.label(
            self._sample_status, "Sampling option support",
            "Which sampler options the running server reports for the selected model. "
            "Unsupported options are not sent.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
        )
        grid.Add(self._sample_status, 0, wx.EXPAND)
        grid.Add((0, 0))
        grid.Add((0, 0))

        for spec in sampling.PARAMETERS:
            grid.Add(
                field_label(spec.label, spec.label, spec.description),
                0, wx.ALIGN_CENTER_VERTICAL,
            )
            row = wx.BoxSizer(wx.HORIZONTAL)
            use = wx.CheckBox(self, label="Override")
            a11y.label(
                use, f"Override {spec.label}",
                f"When checked, send {spec.key} with the selected value. "
                "When unchecked the model's own value is used.",
                role=wx.ROLE_SYSTEM_CHECKBUTTON,
                value_getter=lambda c=use: "on" if c.GetValue() else "off",
            )
            if spec.kind == "int":
                ctrl: wx.SpinCtrlDouble | wx.SpinCtrl | wx.CheckBox = wx.SpinCtrl(
                    self, min=int(spec.minimum), max=int(spec.maximum),
                    initial=int(spec.default),
                )
            else:
                ctrl = wx.SpinCtrlDouble(
                    self, min=spec.minimum, max=spec.maximum,
                    initial=spec.default, inc=spec.step,
                )
                ctrl.SetDigits(spec.digits)
            ctrl.Disable()
            a11y.label(
                ctrl, spec.label,
                f"{spec.description} Disabled means the model's own value is used.",
                role=wx.ROLE_SYSTEM_SPINBUTTON,
                value_getter=lambda c=ctrl, s=spec: (
                    "model default" if not c.IsEnabled()
                    else (f"{c.GetValue():.{s.digits}f}" if s.kind == "float"
                          else str(c.GetValue()))
                ),
            )
            row.Add(use, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
            row.Add(ctrl, 1, wx.EXPAND)
            grid.Add(row, 0, wx.EXPAND)
            grid.Add(
                hint_label(spec.hint, f"{spec.label} explanation"),
                0, wx.ALIGN_CENTER_VERTICAL,
            )
            self._sample_controls[spec.key] = ctrl
            self._sample_checks[spec.key] = use

        memory_header = wx.StaticText(self, label="Conversation memory")
        memory_header.SetFont(wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        a11y.label(memory_header, "Conversation memory settings", role=wx.ROLE_SYSTEM_STATICTEXT)
        grid.Add(memory_header, 0, wx.TOP)
        grid.Add((0, 0))
        grid.Add((0, 0))

        grid.Add(
            field_label(
                "Recent messages", "Recent messages",
                "How many recent messages are always sent verbatim.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.memory_recent = wx.SpinCtrl(self, min=2, max=100, initial=16)
        a11y.label(
            self.memory_recent, "Recent messages",
            "Number of latest messages always included in the model context. "
            "Higher uses more context space.",
            role=wx.ROLE_SYSTEM_SPINBUTTON,
            value_getter=lambda: str(self.memory_recent.GetValue()),
        )
        grid.Add(self.memory_recent, 0, wx.EXPAND)
        grid.Add(
            hint_label("Latest messages kept verbatim.", "Recent messages explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label(
                "Earlier detail excerpts", "Earlier detail excerpts",
                "How many older messages are recalled by keyword when relevant.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.memory_excerpts = wx.SpinCtrl(self, min=0, max=20, initial=4)
        a11y.label(
            self.memory_excerpts, "Earlier detail excerpts",
            "Maximum number of older, keyword-matched messages added as context. "
            "Zero turns keyword recall off.",
            role=wx.ROLE_SYSTEM_SPINBUTTON,
            value_getter=lambda: str(self.memory_excerpts.GetValue()),
        )
        grid.Add(self.memory_excerpts, 0, wx.EXPAND)
        grid.Add(
            hint_label("Recalls exact older details by keyword.", "Earlier details explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label("Rolling summary", "Rolling summary", "Summarize older messages in the background."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.memory_summary = wx.CheckBox(self, label="Summarize older messages")
        a11y.label(
            self.memory_summary, "Rolling summary",
            "Ask the chat model to compress old messages into short factual notes. "
            "The notes are added to context when the conversation gets long.",
            role=wx.ROLE_SYSTEM_CHECKBUTTON,
            value_getter=lambda: "on" if self.memory_summary.GetValue() else "off",
        )
        grid.Add(self.memory_summary, 0, wx.EXPAND)
        grid.Add(
            hint_label("Keeps long chats coherent.", "Rolling summary explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        tts_header = wx.StaticText(self, label="Text to speech (Phonon, offline)")
        tts_header.SetFont(wx.Font(11, wx.FONTFAMILY_DEFAULT, wx.FONTSTYLE_NORMAL, wx.FONTWEIGHT_BOLD))
        a11y.label(tts_header, "Text to speech settings", role=wx.ROLE_SYSTEM_STATICTEXT)
        grid.Add(tts_header, 0, wx.TOP)
        grid.Add((0, 0))
        grid.Add((0, 0))

        self.tts_model_status = wx.StaticText(self, label=speech.model_summary())
        a11y.label(
            self.tts_model_status, "Speech model",
            "Bundled offline Phonon model used to speak messages.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
            value_getter=self.tts_model_status.GetLabel,
        )
        grid.Add(self.tts_model_status, 0, wx.EXPAND)
        grid.Add((0, 0))
        grid.Add((0, 0))

        grid.Add(
            field_label(
                "Speech language", "Speech language",
                "Language used to read numbers, symbols and abbreviations.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.tts_language = wx.ComboBox(self, style=wx.CB_READONLY)
        self.tts_language.AppendItems([label for label, _ in speech.LANGUAGES])
        a11y.label(
            self.tts_language, "Speech language",
            "Language used when normalizing the message before speaking. "
            "The bundled model supports Portuguese, English, Spanish, French and German.",
            role=wx.ROLE_SYSTEM_COMBOBOX, value_getter=self.tts_language.GetValue,
        )
        grid.Add(self.tts_language, 0, wx.EXPAND)
        grid.Add(
            hint_label("Choose the language of the text to speak.", "Speech language explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label(
                "Speech voice", "Speech voice",
                "Bundled Phonon voice used when speaking messages.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.tts_voice = wx.ComboBox(self, style=wx.CB_READONLY)
        self.tts_voice.AppendItems([label for label, _ in speech.voice_choices()])
        a11y.label(
            self.tts_voice, "Speech voice",
            "Choose a voice bundled with the offline Phonon model. Every voice belongs to "
            "Portuguese, English, Spanish, French or German; match it to the speech language. "
            "default uses the model's own voice. Voice files placed in the model's voices "
            "folder appear here after restart.",
            role=wx.ROLE_SYSTEM_COMBOBOX, value_getter=self.tts_voice.GetValue,
        )
        grid.Add(self.tts_voice, 0, wx.EXPAND)
        grid.Add(
            hint_label(
                speech.voice_summary(),
                "Speech voice explanation",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label("Speech rate (%)", "Speech rate", "Speaking rate as a percentage. Negative is slower."),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.tts_rate = wx.SpinCtrl(self, min=-100, max=100, initial=0)
        a11y.label(
            self.tts_rate, "Speech rate",
            "Speaking rate in percent. Negative values slow speech; positive values speed it up.",
            role=wx.ROLE_SYSTEM_SPINBUTTON,
            value_getter=lambda: speech.format_rate(self.tts_rate.GetValue()),
        )
        grid.Add(self.tts_rate, 0, wx.EXPAND)
        grid.Add(
            hint_label("-100 slower, +100 faster.", "Speech rate explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        grid.Add(
            field_label(
                "Automatic speech", "Automatic speech",
                "Speak each finished reply with the selected offline voice.",
            ),
            0, wx.ALIGN_CENTER_VERTICAL,
        )
        self.auto_speak = wx.CheckBox(self, label="Speak replies automatically")
        a11y.label(
            self.auto_speak, "Speak replies automatically",
            "When checked, every finished assistant reply is spoken with the offline "
            "Phonon language, voice and rate above. Stopped, empty and failed replies "
            "are not spoken. The Messages menu still has Speak and Stop speech.",
            role=wx.ROLE_SYSTEM_CHECKBUTTON,
            value_getter=lambda: "on" if self.auto_speak.GetValue() else "off",
        )
        grid.Add(self.auto_speak, 0, wx.EXPAND)
        grid.Add(
            hint_label("Uses the same voice and rate as manual speech.", "Automatic speech explanation"),
            0, wx.ALIGN_CENTER_VERTICAL,
        )

        root.Add(grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

        buttons = wx.BoxSizer(wx.HORIZONTAL)
        self.refresh_button = wx.Button(self, label="&Refresh models")
        a11y.label(
            self.refresh_button, "Refresh models",
            "Fetch the installed model list from the server. Shortcut: Alt+R.",
            role=wx.ROLE_SYSTEM_PUSHBUTTON, shortcut="Alt+R",
        )
        self.test_button = wx.Button(self, label="&Test connection")
        a11y.label(
            self.test_button, "Test connection",
            "Check that the server is reachable and report its version. Shortcut: Alt+T.",
            role=wx.ROLE_SYSTEM_PUSHBUTTON, shortcut="Alt+T",
        )
        buttons.Add(self.refresh_button, 0, wx.RIGHT, 8)
        buttons.Add(self.test_button, 0)
        root.Add(buttons, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)

        self.status = wx.StaticText(self, label="")
        a11y.label(self.status, "Settings status", role=wx.ROLE_SYSTEM_STATICTEXT)
        root.Add(self.status, 0, wx.EXPAND | wx.ALL, 12)

        self.SetSizer(root)
        self.SetScrollRate(0, 16)
        self.FitInside()
        self.Load()

        for ctrl in (
            self.host, self.port, self.model,
            self.temperature, self.max_tokens, self.context,
            self.keep_alive, self.memory_recent, self.memory_excerpts,
            self.tts_language, self.tts_voice, self.tts_rate,
        ):
            ctrl.Bind(wx.EVT_TEXT, self.on_changed)
            ctrl.Bind(wx.EVT_SPINCTRL, self.on_changed)
            ctrl.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_changed)
            # The model combo has its own handler that saves first and then
            # probes capabilities; the generic handler would race with it.
            if ctrl.GetId() != self.model.GetId():
                ctrl.Bind(wx.EVT_COMBOBOX, self.on_changed)
        for ctrl in self._sample_controls.values():
            ctrl.Bind(wx.EVT_TEXT, self.on_changed)
            ctrl.Bind(wx.EVT_SPINCTRL, self.on_changed)
            ctrl.Bind(wx.EVT_SPINCTRLDOUBLE, self.on_changed)
        for check in self._sample_checks.values():
            check.Bind(wx.EVT_CHECKBOX, self.on_sample_toggle)
        self.memory_summary.Bind(wx.EVT_CHECKBOX, self.on_changed)
        self.think.Bind(wx.EVT_CHECKBOX, self.on_changed)
        self.auto_speak.Bind(wx.EVT_CHECKBOX, self.on_changed)
        self.model.Bind(wx.EVT_COMBOBOX, self.on_model_selected)
        self.refresh_button.Bind(wx.EVT_BUTTON, self.on_refresh)
        self.test_button.Bind(wx.EVT_BUTTON, self.on_test)

        self._loading = False

    def Load(self) -> None:
        settings = self.store.get_all()
        self.host.SetValue(settings["host"])
        self.port.SetValue(_safe_int(settings["port"], 11434, 1, 65535))
        self.temperature.SetValue(_safe_float(settings["temperature"], 0.8, 0.0, 2.0))
        self.max_tokens.SetValue(_safe_int(settings["max_tokens"], 512, 1, 65536))
        self.context.SetValue(_safe_int(settings["context"], 4096, 512, 262144))
        saved_keep_alive = settings.get("keep_alive", "5m")
        keep_alive_label = next(
            (label for label, value in KEEP_ALIVE_OPTIONS if value == saved_keep_alive),
            KEEP_ALIVE_OPTIONS[0][0],
        )
        self.keep_alive.SetValue(keep_alive_label)
        self.think.SetValue(_safe_bool(settings["think"], False))
        for spec in sampling.PARAMETERS:
            ctrl = self._sample_controls[spec.key]
            check = self._sample_checks[spec.key]
            raw = (settings.get(spec.key) or "").strip()
            value = spec.coerce(raw) if raw else None
            if value is None:
                check.SetValue(False)
                ctrl.SetValue(int(spec.default) if spec.kind == "int" else spec.default)
                ctrl.Disable()
            else:
                check.SetValue(True)
                ctrl.SetValue(int(value) if spec.kind == "int" else float(value))
                ctrl.Enable()
        self.memory_recent.SetValue(
            _safe_int(settings["memory_recent_messages"], 16, 2, 100)
        )
        self.memory_excerpts.SetValue(
            _safe_int(settings["memory_excerpt_count"], 4, 0, 20)
        )
        self.memory_summary.SetValue(
            _safe_bool(settings["memory_summary_enabled"], True)
        )
        saved_model = settings.get("model", "")
        if saved_model:
            self.model.Append(saved_model)
            self.model.SetValue(saved_model)

        self.tts_language.SetValue(
            speech.language_label(settings.get("ptts_language", speech.DEFAULT_LANGUAGE))
        )
        voices = [label for label, _ in speech.voice_choices()]
        self.tts_voice.Clear()
        self.tts_voice.AppendItems(voices)
        saved_voice = (
            (settings.get("ptts_voice") or speech.DEFAULT_VOICE).strip()
            or speech.DEFAULT_VOICE
        )
        saved_label = speech.voice_label(saved_voice)
        if saved_label not in voices:
            self.tts_voice.Append(saved_label)
        self.tts_voice.SetValue(saved_label)
        self.tts_rate.SetValue(speech.rate_percent(settings.get("ptts_rate", "0")))
        self.tts_model_status.SetLabel(speech.model_summary())
        self.auto_speak.SetValue(_safe_bool(settings.get("auto_speak"), False))
        self.FitInside()
        self.set_status("Settings are saved automatically.")
        self._detect_capabilities()
        self._detect_sampling()

    def set_status(self, text: str) -> None:
        text = text[:300]
        self.status.SetLabel(text)

    def on_sample_toggle(self, event: wx.CommandEvent) -> None:
        for key, check in self._sample_checks.items():
            self._sample_controls[key].Enable(check.GetValue())
        if not self._loading:
            self.save()
        self.FitInside()
        if not self._loading:
            self._detect_sampling()
        event.Skip()

    def on_model_selected(self, event: wx.CommandEvent) -> None:
        # The combo box is the source of truth. Save it before probing so a
        # detection result cannot be discarded by a stale settings snapshot.
        self.save()
        debuglog.write(f"model changed to {self.model.GetValue()!r}")
        self._detect_capabilities(force=True)
        self._detect_sampling()
        event.Skip()

    def _capability_summary(self, value: capabilities.ModelCapabilities) -> str:
        names: list[str] = []
        if value.vision:
            names.append("vision")
        if value.speech:
            names.append("speech")
        found = ", ".join(names) if names else "none detected"
        summary = f"{value.model}: {found}"
        if value.source.endswith(" show"):
            # The HTTP API did not answer; the CLI still knows the model, but
            # chat needs the configured server to be reachable.
            host = (self.host.GetValue() or "127.0.0.1").strip()
            port = self.port.GetValue() or 11434
            summary += f" [CLI fallback: check server {host}:{port}]"
        if value.voices:
            preview = ", ".join(value.voices[:4])
            if len(value.voices) > 4:
                preview += f", +{len(value.voices) - 4} more"
            summary += f". Voices: {preview}"
        return summary

    def _detect_capabilities(self, force: bool = False) -> None:
        """Probe the selected model off the UI thread and update media controls."""
        # Read the visible controls, not the stored snapshot: EVT_COMBOBOX may
        # run before a generic save handler, and the combo is the source of
        # truth for the selected model.
        host = (self.host.GetValue() or "127.0.0.1").strip()
        port = self.port.GetValue() or 11434
        model = (self.model.GetValue() or "").strip()
        key = (host, str(port), model)
        # Invalidate results from an earlier model selection. Without this,
        # quickly changing models can apply the previous model's capabilities.
        self._capability_generation += 1
        generation = self._capability_generation
        if not model:
            self.capabilities_label.SetLabel("No model selected.")
            debuglog.write("capabilities skipped: no model selected")
            return
        debuglog.write(
            f"capabilities detect start gen={generation} host={host!r} "
            f"port={port!r} model={model!r} force={force}"
        )
        cached = capabilities.cached(host, port, model)
        if cached is not None and not force:
            debuglog.write(f"capabilities cache hit gen={generation} model={model!r}")
            self._apply_capabilities(cached, generation)
            return
        if (
            self._capability_thread is not None
            and self._capability_thread.is_alive()
            and not force
        ):
            return

        self.capabilities_label.SetLabel(f"Checking {model}...")
        self._capability_thread = threading.Thread(
            target=self._run_capability_detection,
            args=(host, port, model, force, generation),
            daemon=True,
        )
        self._capability_thread.start()

    def _run_capability_detection(
        self, host: str, port: int | str, model: str, force: bool, generation: int
    ) -> None:
        try:
            value = capabilities.detect(host, port, model, force=force)
        except Exception as exc:  # noqa: BLE001 - detection is best-effort
            value = capabilities.ModelCapabilities.unknown(
                model, f"detection failed: {str(exc)[:80]}"
            )
        debuglog.write(
            f"capabilities detect done gen={generation} model={model!r} "
            f"source={value.source!r} vision={value.vision} "
            f"speech={value.speech} voices={len(value.voices)}"
        )
        if value.source.endswith(" show"):
            debuglog.write(
                f"capabilities warning gen={generation}: HTTP API at {host}:{port} "
                f"did not answer; using local CLI. Check Settings > Port."
            )
        if wx.IsMainThread():
            self._apply_capabilities(value, generation)
        else:
            wx.CallAfter(self._apply_capabilities, value, generation)

    def _apply_capabilities(
        self, value: capabilities.ModelCapabilities, generation: int | None = None
    ) -> None:
        if not self:
            return
        if generation is not None and generation != self._capability_generation:
            debuglog.write(
                f"capabilities ignored stale gen={generation} "
                f"current={self._capability_generation} model={value.model!r}"
            )
            return
        # Compare against the visible combo, not the stored snapshot. A stale
        # settings value was the reason a newly selected model never applied.
        current_model = (self.model.GetValue() or "").strip()
        if (value.model or "").strip() != current_model:
            debuglog.write(
                f"capabilities ignored model={value.model!r} combo={current_model!r}"
            )
            return
        summary = self._capability_summary(value)
        self.capabilities_label.SetLabel(summary[:160])
        self.set_status(f"Capabilities: {summary}"[:300])
        debuglog.write(
            f"capabilities applied gen={generation} model={value.model!r} "
            f"vision={value.vision} speech={value.speech}"
        )
        if self.on_capabilities is not None:
            self.on_capabilities(value)

    def _sampling_enabled(self) -> bool:
        return any(check.GetValue() for check in self._sample_checks.values())

    def _detect_sampling(self) -> None:
        """Ask the server which sampler names the selected model accepts."""
        host = (self.host.GetValue() or "127.0.0.1").strip()
        port = self.port.GetValue() or 11434
        model = (self.model.GetValue() or "").strip()
        if not self._sampling_enabled():
            self._sampling_generation += 1
            self._sample_status.SetLabel(
                "Sampling options: all overrides are off; the model's own values are used."
            )
            return
        if not model:
            self._sampling_generation += 1
            self._sample_status.SetLabel("Sampling options: no model selected.")
            return
        cached = sampling.cached_support(host, port, model)
        if cached is not None:
            self._sampling_generation += 1
            self._apply_sampling(cached, self._sampling_generation, model)
            return
        if (
            self._sampling_thread is not None
            and self._sampling_thread.is_alive()
            and self._sample_model == model
        ):
            # Keep the current generation: the running probe will apply its
            # result to this same model when it finishes.
            return
        self._sampling_generation += 1
        generation = self._sampling_generation
        self._sample_model = model
        context = self.context.GetValue()
        self._sample_status.SetLabel(f"Sampling options: checking {model}...")
        self._sampling_thread = threading.Thread(
            target=self._run_sampling_probe,
            args=(host, port, model, generation, context),
            daemon=True,
        )
        self._sampling_thread.start()

    def _run_sampling_probe(
        self,
        host: str,
        port: int | str,
        model: str,
        generation: int,
        context: int | None,
    ) -> None:
        try:
            supported = sampling.probe_support(
                host, port, model, context=context
            )
        except Exception as exc:  # noqa: BLE001 - never break the settings tab
            debuglog.write(f"sampling probe failed: {str(exc)[:200]}")
            supported = None
        if wx.IsMainThread():
            self._apply_sampling(supported, generation, model)
        else:
            wx.CallAfter(self._apply_sampling, supported, generation, model)

    def _apply_sampling(
        self,
        supported: frozenset[str] | None,
        generation: int,
        model: str,
    ) -> None:
        if not self or generation != self._sampling_generation:
            return
        if (self.model.GetValue() or "").strip() != model:
            return
        self._sample_status.SetLabel(sampling.support_summary(supported)[:300])
        debuglog.write(
            f"sampling support model={model!r} "
            f"keys={','.join(sorted(supported)) if supported is not None else 'unknown'}"
        )

    def save(self) -> None:
        if self._loading:
            return
        keep_alive = next(
            (value for label, value in KEEP_ALIVE_OPTIONS if label == self.keep_alive.GetValue()),
            "5m",
        )
        values: dict[str, Any] = {
            "host": self.host.GetValue().strip(),
            "port": self.port.GetValue(),
            "model": self.model.GetValue().strip(),
            "temperature": self.temperature.GetValue(),
            "max_tokens": self.max_tokens.GetValue(),
            "context": self.context.GetValue(),
            "keep_alive": keep_alive,
            "think": "1" if self.think.GetValue() else "0",
            "memory_recent_messages": self.memory_recent.GetValue(),
            "memory_excerpt_count": self.memory_excerpts.GetValue(),
            "memory_summary_enabled": "1" if self.memory_summary.GetValue() else "0",
            "ptts_language": speech.language_code(self.tts_language.GetValue()),
            "ptts_voice": speech.voice_name(self.tts_voice.GetValue()) or speech.DEFAULT_VOICE,
            "ptts_rate": str(self.tts_rate.GetValue()),
            "auto_speak": "1" if self.auto_speak.GetValue() else "0",
        }
        for spec in sampling.PARAMETERS:
            if not self._sample_checks[spec.key].GetValue():
                values[spec.key] = ""
                continue
            ctrl = self._sample_controls[spec.key]
            if spec.kind == "int":
                values[spec.key] = str(int(ctrl.GetValue()))
            else:
                values[spec.key] = f"{float(ctrl.GetValue()):.{spec.digits}f}"
        self.store.set_settings(values)

    def on_changed(self, event: wx.CommandEvent) -> None:
        if not self._loading:
            self.save()
        event.Skip()

    def client(self) -> OllamaClient:
        return OllamaClient(self.host.GetValue(), self.port.GetValue())

    def refresh_models(self, silent: bool = False) -> None:
        current = self.model.GetValue().strip()
        wx.BeginBusyCursor()
        try:
            names = self.client().list_models()
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"Could not list models: {exc}")
            if not silent:
                wx.MessageBox(str(exc), "Connection error", wx.OK | wx.ICON_ERROR)
            return
        finally:
            wx.EndBusyCursor()

        if current and current not in names:
            names.insert(0, current)
        self.model.Clear()
        self.model.AppendItems(names)
        if current in names:
            self.model.SetValue(current)
        elif names:
            self.model.SetValue(names[0])

        self.save()
        capabilities.clear()
        self.set_status(
            f"{len(names)} chat model(s). Using: {self.model.GetValue() or '(none)'}"
        )
        self._detect_capabilities(force=True)
        self._detect_sampling()

    def on_refresh(self, event: wx.CommandEvent) -> None:
        self.refresh_models()

    def on_test(self, event: wx.CommandEvent) -> None:
        client = self.client()
        wx.BeginBusyCursor()
        try:
            version = client.get_version()
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"Connection failed: {exc}")
            wx.MessageBox(
                f"Could not connect to {client.base_url}\n\n{exc}",
                "Connection test",
                wx.OK | wx.ICON_ERROR,
            )
            return
        finally:
            wx.EndBusyCursor()
        self._detect_sampling()
        self.set_status(f"Connected to {client.base_url} (version {version})")
        wx.MessageBox(
            f"Connected successfully.\n\n"
            f"Server: {client.base_url}\n"
            f"Version: {version}\n"
            f"Model: {self.model.GetValue() or '(none)'}",
            "Connection test",
            wx.OK | wx.ICON_INFORMATION,
        )


# ------------------------------------------------------------------- conversation list


class ConversationPanel(wx.Panel):
    def __init__(
        self,
        parent: wx.Window,
        db: Database,
        on_select: Callable[[int | None], None],
        on_created: Callable[[int], None],
        on_deleted: Callable[[int], None],
        on_open: Callable[[int], None],
        on_changed: Callable[[int], None],
    ) -> None:
        super().__init__(parent)
        self.db = db
        self.on_select = on_select
        self.on_created = on_created
        self.on_deleted = on_deleted
        self.on_open = on_open
        self.on_changed = on_changed
        self._conversations: list[dict[str, Any]] = []
        self._current_id: int | None = None

        sizer = wx.BoxSizer(wx.VERTICAL)
        list_label = wx.StaticText(self, label="Conversations")
        a11y.label(
            list_label, "Conversations",
            "Your saved chats. Use Up and Down arrows to open one.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
        )
        sizer.Add(list_label, 0, wx.TOP | wx.LEFT, 8)
        self.list = wx.ListBox(self, style=wx.LB_SINGLE | wx.LB_ALWAYS_SB, size=(280, -1))
        a11y.label(
            self.list, "Conversations",
            "Use Up and Down arrows to select and open a conversation. "
            "Press the Menu key or Shift+F10 for New chat, Open, Rename and Delete.",
            role=wx.ROLE_SYSTEM_LIST,
            shortcut="Up/Down",
        )
        sizer.Add(self.list, 1, wx.EXPAND | wx.ALL, 8)

        hint = wx.StaticText(
            self,
            label="Use Up / Down to open a chat.\n"
            "Press Menu or Shift+F10 for New chat, Open, Rename and Delete.",
        )
        a11y.label(
            hint, "Keyboard hints",
            "Up and Down open a chat. The Menu key or Shift+F10 opens the context menu "
            "with New chat, Open, Rename and Delete.",
            role=wx.ROLE_SYSTEM_STATICTEXT,
        )
        hint.SetForegroundColour(wx.Colour(100, 100, 100))
        sizer.Add(hint, 0, wx.LEFT | wx.BOTTOM, 8)

        self.SetSizer(sizer)

        self.list.Bind(wx.EVT_LISTBOX, self.on_list_select)
        self.list.Bind(wx.EVT_KEY_UP, self.on_key_up)
        self.list.Bind(wx.EVT_RIGHT_DOWN, self.on_right_click)
        self.list.Bind(wx.EVT_CONTEXT_MENU, self.on_context_menu)
        self.list.Bind(wx.EVT_LISTBOX_DCLICK, self.on_double_click)

    # ------------------------------------------------------------------ helpers

    def refresh(self, preferred_id: int | None = None) -> None:
        self._conversations = self.db.list_conversations()
        self.list.Clear()
        for conv in self._conversations:
            prompt = " [roleplay]" if conv["system_prompt"].strip() else ""
            self.list.Append(f"{conv['title']}{prompt}   ({conv['updated_at'][5:]})")

        wanted = preferred_id if preferred_id is not None else self._current_id
        target: int | None = None
        target_index = wx.NOT_FOUND
        for index, conv in enumerate(self._conversations):
            if wanted is not None and conv["id"] == wanted:
                target = conv["id"]
                target_index = index
                break
        if target is None and self._conversations:
            target = self._conversations[0]["id"]
            target_index = 0

        self._current_id = target
        if target_index != wx.NOT_FOUND:
            self.list.SetSelection(target_index)
        self.on_select(target)

    def _id_at(self, index: int) -> int | None:
        if 0 <= index < len(self._conversations):
            return int(self._conversations[index]["id"])
        return None

    # ------------------------------------------------------------------- events

    def on_list_select(self, event: wx.CommandEvent) -> None:
        conv_id = self._id_at(event.GetSelection())
        if conv_id is not None and conv_id != self._current_id:
            self._current_id = conv_id
            self.on_select(conv_id)
        event.Skip()

    def on_key_up(self, event: wx.KeyEvent) -> None:
        navigation = {
            wx.WXK_UP, wx.WXK_DOWN, wx.WXK_HOME, wx.WXK_END,
            wx.WXK_PAGEUP, wx.WXK_PAGEDOWN,
        }
        if event.GetKeyCode() in navigation:
            conv_id = self._id_at(self.list.GetSelection())
            if conv_id is not None and conv_id != self._current_id:
                self._current_id = conv_id
                self.on_select(conv_id)
        event.Skip()

    def on_right_click(self, event: wx.MouseEvent) -> None:
        hit = self.list.HitTest(event.GetPosition())
        index = hit[0] if isinstance(hit, tuple) else hit
        if index != wx.NOT_FOUND:
            conv_id = self._id_at(index)
            if conv_id is not None:
                self.list.SetSelection(index)
                self._current_id = conv_id
                self.on_select(conv_id)
        self.show_context_menu(event.GetPosition())

    def on_context_menu(self, event: wx.ContextMenuEvent) -> None:
        # Fired by the Menu key / Shift+F10 as well as right-click on some platforms.
        self.show_context_menu()

    def show_context_menu(self, pos: wx.Point | None = None) -> None:
        menu = wx.Menu()
        new_item = menu.Append(wx.ID_NEW, "&New chat")
        menu.Bind(wx.EVT_MENU, self.on_new, new_item)
        if self._current_id is not None:
            menu.AppendSeparator()
            open_item = menu.Append(wx.ID_OPEN, "&Open in separate window")
            rename_item = menu.Append(wx.ID_EDIT, "&Rename...")
            delete_item = menu.Append(wx.ID_DELETE, "&Delete")
            menu.Bind(wx.EVT_MENU, self._menu_open, open_item)
            menu.Bind(wx.EVT_MENU, self._menu_rename, rename_item)
            menu.Bind(wx.EVT_MENU, self._menu_delete, delete_item)
        self.PopupMenu(menu, pos or wx.Point(10, 10))
        menu.Destroy()

    def on_double_click(self, event: wx.CommandEvent) -> None:
        if self._current_id is not None:
            self.on_open(self._current_id)

    def on_new(self, event: wx.CommandEvent) -> None:
        conv_id = self.db.create_conversation()
        self.on_created(conv_id)

    def delete_conversation(self) -> None:
        conv_id = self._current_id
        if conv_id is None:
            return
        conv = self.db.get_conversation(conv_id)
        title = conv["title"] if conv else "this chat"
        answer = wx.MessageBox(
            f"Delete '{title}' and all its messages?",
            "Delete conversation",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_QUESTION,
        )
        if answer != wx.YES:
            return
        self.db.delete_conversation(conv_id)
        self._current_id = None
        self.on_deleted(conv_id)

    def _menu_open(self, event: wx.CommandEvent) -> None:
        if self._current_id is not None:
            self.on_open(self._current_id)

    def _menu_rename(self, event: wx.CommandEvent) -> None:
        conv_id = self._current_id
        if conv_id is None:
            return
        conv = self.db.get_conversation(conv_id)
        dialog = wx.TextEntryDialog(self, "New title:", "Rename conversation", conv["title"] if conv else "")
        if dialog.ShowModal() == wx.ID_OK:
            title = dialog.GetValue().strip()
            if title:
                self.db.update_title(conv_id, title, auto_title=False)
                self.refresh(preferred_id=conv_id)
                self.on_changed(conv_id)
        dialog.Destroy()

    def _menu_delete(self, event: wx.CommandEvent) -> None:
        self.delete_conversation()


# ------------------------------------------------------------------ standalone window


class ChatWindow(wx.Frame):
    def __init__(
        self,
        parent: wx.Window,
        db: Database,
        settings_provider: Callable[[], dict[str, str]],
        conv_id: int,
        on_changed: Callable[[int], None] | None = None,
        on_close: Callable[["ChatWindow"], None] | None = None,
        ready_event: threading.Event | None = None,
    ) -> None:
        conv = db.get_conversation(conv_id)
        title = conv["title"] if conv else "Chat"
        super().__init__(parent, title=f"Interactive AI Chat - {title}", size=(820, 760))
        self.db = db
        self.conv_id = conv_id
        self.on_changed = on_changed
        self.on_close_callback = on_close
        self.SetName(f"Interactive AI Chat window: {title}")
        self.CreateStatusBar()

        self.panel = ChatPanel(
            self,
            db,
            settings_provider,
            conv_id,
            on_changed=self._message_changed,
            on_status=self.SetStatusText,
            ready_event=ready_event,
        )
        self.Bind(wx.EVT_CLOSE, self._on_close_event)

    def _message_changed(self, conv_id: int) -> None:
        conv = self.db.get_conversation(conv_id)
        if conv:
            self.SetTitle(f"Interactive AI Chat - {conv['title']}")
            self.SetName(f"Interactive AI Chat window: {conv['title']}")
        if self.on_changed is not None:
            self.on_changed(conv_id)

    def _on_close_event(self, event: wx.CloseEvent) -> None:
        self.panel._alive = False
        self.panel._cancel_event.set()
        self.panel._speak_cancel_event.set()
        if self.on_close_callback is not None:
            self.on_close_callback(self)
        self.Destroy()


# ------------------------------------------------------------------------- main frame


class MainFrame(wx.Frame):
    def __init__(
        self,
        parent: wx.Window | None,
        settings_path: str | Path | None = None,
    ) -> None:
        super().__init__(parent, title="Interactive AI Chat", size=(1200, 780))
        self.SetName("Interactive AI Chat main window")
        self.db = Database()
        self.settings_store = SettingsStore(settings_path) if settings_path else SettingsStore()
        if self.settings_store.was_missing:
            self.settings_store.migrate_from(self.db.get_all_settings())
        self.settings_provider: Callable[[], dict[str, str]] = self.settings_store.get_all
        self.chat_windows: set[ChatWindow] = set()
        self._alive = True
        self._model_ready = threading.Event()
        self._preload_thread: threading.Thread | None = None
        self._preload_done: tuple[str, int] | None = None
        self._preload_lock = threading.Lock()

        self.notebook = wx.Notebook(self)
        self.chat_tab = wx.Panel(self.notebook)
        self.settings_tab = SettingsPanel(
            self.notebook,
            self.settings_store,
            on_capabilities=self.chat_capabilities_changed,
        )

        self.conversation_panel = ConversationPanel(
            self.chat_tab,
            self.db,
            on_select=self.select_conversation,
            on_created=self.conversation_created,
            on_deleted=self.conversation_deleted,
            on_open=self.open_chat_window,
            on_changed=self.conversation_changed,
        )
        self.chat_panel = ChatPanel(
            self.chat_tab,
            self.db,
            self.settings_provider,
            on_changed=self.conversation_changed,
            on_status=self.SetStatusText,
            ready_event=self._model_ready,
        )

        chat_sizer = wx.BoxSizer(wx.HORIZONTAL)
        chat_sizer.Add(self.conversation_panel, 0, wx.EXPAND | wx.TOP | wx.BOTTOM | wx.LEFT, 4)
        chat_sizer.Add(self.chat_panel, 1, wx.EXPAND | wx.ALL, 4)
        self.chat_tab.SetSizer(chat_sizer)

        root = wx.BoxSizer(wx.VERTICAL)
        root.Add(self.notebook, 1, wx.EXPAND)
        self.SetSizer(root)

        self.notebook.AddPage(self.chat_tab, "Chat")
        self.notebook.AddPage(self.settings_tab, "Settings")
        self.notebook.SetName("Main sections")
        self.chat_tab.SetName("Chat tab")
        self.settings_tab.SetName("Settings tab")

        self.CreateStatusBar()
        self.SetStatusText("Ready. Set up Ollama/xollama in Settings if needed.")
        self.Bind(wx.EVT_CLOSE, self.on_close)
        self.preload_chat_model()

    # -------------------------------------------------------------- conversations

    def select_conversation(self, conv_id: int | None) -> None:
        if self.chat_panel.conv_id != conv_id:
            self.chat_panel.set_conversation(conv_id)

    def conversation_created(self, conv_id: int) -> None:
        self.conversation_panel.refresh(preferred_id=conv_id)
        self.SetStatusText("New chat created. Write a system prompt for roleplay if you like.")
        a11y.focus(self.chat_panel.input)

    def conversation_deleted(self, conv_id: int) -> None:
        remaining = self.db.list_conversations()
        next_id = remaining[0]["id"] if remaining else None
        if self.chat_panel.conv_id == conv_id:
            self.chat_panel.set_conversation(next_id)
        self.conversation_panel.refresh(preferred_id=next_id)
        self.SetStatusText("Conversation deleted.")

    def conversation_changed(self, conv_id: int) -> None:
        self.conversation_panel.refresh()

    def open_chat_window(self, conv_id: int) -> None:
        window = ChatWindow(
            self,
            self.db,
            self.settings_provider,
            conv_id,
            on_changed=self.conversation_changed,
            on_close=self.chat_window_closed,
            ready_event=self._model_ready,
        )
        self.chat_windows.add(window)
        window.Show()
        wx.CallAfter(a11y.focus, window.panel.input)

    def chat_window_closed(self, window: ChatWindow) -> None:
        self.chat_windows.discard(window)

    def chat_capabilities_changed(self, value: capabilities.ModelCapabilities) -> None:
        """Apply a detected capability set to every open chat composer."""
        if not hasattr(self, "chat_panel"):
            # SettingsPanel.Load can finish before ChatPanel is constructed.
            return
        debuglog.write(
            f"chat capabilities callback model={value.model!r} vision={value.vision}"
        )
        self.chat_panel.apply_capabilities(value)
        for window in list(self.chat_windows):
            try:
                window.panel.apply_capabilities(value)
            except Exception:  # noqa: BLE001 - a closing window must not break this
                pass

    def initial_load(self) -> None:
        self.conversation_panel.refresh()
        self.settings_tab.refresh_models(silent=True)
        self.preload_chat_model()

    def preload_chat_model(self) -> None:
        """Load the chat model in the background so the first reply is not delayed.

        The request carries the same ``num_ctx`` the chat will send. Ollama/xollama
        unloads and reloads a model whose load-time options differ, and a 9B
        model at a large context can take minutes to reload, so warming it with
        a mismatched context is worse than not warming it at all.
        """
        settings = self.settings_store.get_all()
        model = (settings.get("model") or "").strip()
        if not model:
            self._model_ready.set()
            return
        context = _safe_int(settings.get("context"), 4096, 512, 262144)
        target = (model, context)
        if self._preload_done == target:
            self._model_ready.set()
            return
        with self._preload_lock:
            if self._preload_thread is not None and self._preload_thread.is_alive():
                return
            self._model_ready.clear()
            keep_alive = (settings.get("keep_alive") or "5m").strip()
            if keep_alive == "-1":
                keep_alive = -1
            client = OllamaClient(
                settings.get("host", "127.0.0.1"),
                settings.get("port", 11434),
                timeout=MODEL_LOAD_TIMEOUT,
            )

            def work() -> None:
                debuglog.write(f"preload starting model={model!r} num_ctx={context}")
                try:
                    loaded_context = client.loaded_context_length(model)
                    if loaded_context == context:
                        debuglog.write(
                            f"preload skipped: loaded with num_ctx={loaded_context}"
                        )
                        self._preload_done = target
                        return
                    if loaded_context is None and model in client.loaded_models():
                        # Older servers do not report the context size. Do not
                        # force a reload we cannot justify.
                        debuglog.write(
                            "preload skipped: model already loaded (context unknown)"
                        )
                        self._preload_done = target
                        return
                    client.preload(
                        model, keep_alive, options={"num_ctx": context}
                    )
                    self._preload_done = target
                    debuglog.write(f"preload finished num_ctx={context}")
                except Exception as exc:  # noqa: BLE001 - preload is best-effort
                    debuglog.write(f"preload failed: {str(exc)[:200]}")
                finally:
                    self._model_ready.set()

            self._preload_thread = threading.Thread(target=work, daemon=True)
            self._preload_thread.start()

    def on_close(self, event: wx.CloseEvent) -> None:
        self._alive = False
        # Signal streaming workers to stop before the database connection closes.
        self.chat_panel._alive = False
        self.chat_panel._cancel_event.set()
        self.chat_panel._speak_cancel_event.set()
        for window in list(self.chat_windows):
            try:
                window.Destroy()
            except Exception:
                pass
        self.chat_windows.clear()
        try:
            self.db.close()
        except Exception:
            pass
        event.Skip()


class ChatApp(wx.App):
    def OnInit(self) -> bool:
        frame = MainFrame(None)
        self.SetTopWindow(frame)
        frame.Show()
        wx.CallAfter(frame.initial_load)
        return True


def main() -> None:
    app = ChatApp(False)
    app.MainLoop()


if __name__ == "__main__":
    main()
