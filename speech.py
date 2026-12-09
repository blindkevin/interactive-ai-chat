"""Offline speech synthesis with Phonon (``ptts``), streamed to the sound card.

The multilingual q8 GGUF checkpoint is bundled in
``models/phonon-40m-multilingual-q8`` beside the source files, and beside
``main.exe`` in compiled builds. ``play_stream`` consumes float32 PCM chunks
from ptts, converts them to int16 and writes them to a ``sounddevice`` output
stream while the rest of the sentence is still being generated, so speaking
starts before synthesis finishes. No network access, ffmpeg or cloud speech
service is involved.
"""

from __future__ import annotations

import io
import json
import threading
import wave
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np
except Exception:  # noqa: BLE001 - report a friendly error when Speak is used
    np = None  # type: ignore[assignment]

try:
    import ptts
    _PTTS_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001 - report a friendly error when Speak is used
    ptts = None  # type: ignore[assignment]
    _PTTS_ERROR = str(exc) or exc.__class__.__name__

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001 - report a friendly error when Speak is used
    sd = None  # type: ignore[assignment]

from paths import data_dir

MODEL_DIRECTORY = Path("models") / "phonon-40m-multilingual-q8"
MODEL_QUANT = "q8_0"
DEFAULT_LANGUAGE = "pt"
DEFAULT_VOICE = "Davi"

# The multilingual checkpoint was trained for these five languages. The label
# is what Settings shows; the code is what ptts receives.
LANGUAGES: tuple[tuple[str, str], ...] = (
    ("Portuguese (pt)", "pt"),
    ("English (en)", "en"),
    ("Spanish (es)", "es"),
    ("French (fr)", "fr"),
    ("German (de)", "de"),
)

_ENGINE: Any = None
_ENGINE_KEY: tuple[str, str, str] | None = None
_ENGINE_LOCK = threading.RLock()
# One playback at a time: ptts conditions belong to the loaded model.
_SPEAK_LOCK = threading.Lock()


def _looks_like_model(folder: Path) -> bool:
    return (
        (folder / "config.json").is_file()
        and (folder / "tokenizer.json").is_file()
        and (folder / "model.q8.gguf").is_file()
    )


def model_dir() -> Path:
    """Folder holding the bundled Phonon checkpoint, in source or compiled builds."""
    candidates = [
        data_dir() / MODEL_DIRECTORY,
        Path(__file__).resolve().parent / MODEL_DIRECTORY,
    ]
    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if _looks_like_model(candidate):
            return candidate
    return candidates[0].resolve()


def model_summary() -> str:
    """Short description for the Settings tab."""
    folder = model_dir()
    if not _looks_like_model(folder):
        return f"Model missing: expected config.json, tokenizer.json and model.q8.gguf in {folder}"
    weights = folder / "model.q8.gguf"
    size_mb = weights.stat().st_size // (1024 * 1024) if weights.is_file() else 0
    voices = available_voices()
    return (
        f"Offline Phonon 40m multilingual, Q8 weights ({size_mb} MB), "
        f"{len(voices)} voice(s). No internet needed."
    )


def available_voices() -> tuple[str, ...]:
    """Voices found in the checkpoint folder, with the model default first."""
    folder = model_dir() / "voices"
    names: set[str] = set()
    if folder.is_dir():
        names = {path.stem for path in folder.glob("*.safetensors") if path.is_file()}
    return ("default", *sorted(names, key=str.casefold))


def _voice_rows() -> list[dict]:
    """Catalog metadata for the bundled voices, when ``voices.json`` exists."""
    manifest = model_dir() / "voices" / "voices.json"
    if not manifest.is_file():
        return []
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        row for row in rows
        if isinstance(row, dict) and str(row.get("name") or "").strip()
    ]


def voice_choices() -> tuple[tuple[str, str], ...]:
    """Settings labels and stored names, grouped by language.

    The label adds the language code (``Davi (pt)``) so a long catalog stays
    understandable; the second item is the bare name written to settings.ini.
    """
    names = available_voices()
    languages = {
        str(row.get("name") or "").strip(): str(row.get("language") or "").strip()
        for row in _voice_rows()
    }
    order = {code: index for index, code in enumerate(("pt", "en", "es", "fr", "de"))}
    entries: list[tuple[str, str]] = []
    for name in names:
        language = languages.get(name, "")
        if name == "default":
            entries.append(("default (model)", "default"))
        elif language:
            entries.append((f"{name} ({language})", name))
        else:
            entries.append((name, name))
    entries.sort(
        key=lambda entry: (
            0 if entry[1] == "default" else 1,
            order.get(languages.get(entry[1], ""), len(order)),
            entry[1].casefold(),
        )
    )
    return tuple(entries)


def voice_label(name: Any) -> str:
    """Return the Settings label for a stored voice name."""
    target = str(name or "").strip()
    for label, value in voice_choices():
        if value == target:
            return label
    return target or "default (model)"


def voice_name(value: Any) -> str:
    """Return the stored voice name for a Settings label or bare name."""
    text = str(value or "").strip()
    for label, name in voice_choices():
        if text in (label, name):
            return name
    return text or DEFAULT_VOICE


def voice_summary() -> str:
    """One-line count of bundled voices per language, for Settings."""
    voices = available_voices()
    total = len(voices) - (1 if voices and voices[0] == "default" else 0)
    counts: dict[str, int] = {}
    for row in _voice_rows():
        language = str(row.get("language") or "").strip()
        if language:
            counts[language] = counts.get(language, 0) + 1
    if counts:
        order = ("pt", "en", "es", "fr", "de")
        parts = [f"{counts[code]} {code}" for code in order if code in counts]
        extra = sum(value for code, value in counts.items() if code not in order)
        if extra:
            parts.append(f"{extra} other")
        detail = ", ".join(parts)
        return f"{total} voices: {detail}."
    return f"{total} bundled Phonon voices; match the voice to the speech language."


def language_code(value: Any) -> str:
    """Return a language code that the bundled model understands."""
    text = str(value or "").strip().casefold()
    for label, code in LANGUAGES:
        if text in (code, label.casefold()):
            return code
    return DEFAULT_LANGUAGE


def language_label(value: Any) -> str:
    """Return the Settings label for a stored language code."""
    code = language_code(value)
    for label, candidate in LANGUAGES:
        if candidate == code:
            return label
    return LANGUAGES[0][0]


def rate_percent(value: Any) -> int:
    """Return a speech rate as a signed whole percentage in [-100, 100]."""
    try:
        text = str(value).strip().replace("%", "").replace("+", "").replace(" ", "")
        return max(-100, min(100, int(round(float(text)))))
    except (TypeError, ValueError):
        return 0


def format_rate(value: Any) -> str:
    """Format a setting as a signed percentage such as ``+10%``."""
    return f"{rate_percent(value):+d}%"


def _duration_delta(value: Any) -> float:
    """Convert ``+20%`` (faster) to Phonon's negative duration delta."""
    return -rate_percent(value) / 100.0


def _get_engine(language: Any) -> Any:
    global _ENGINE, _ENGINE_KEY
    if ptts is None:
        detail = f" ({_PTTS_ERROR})" if _PTTS_ERROR else ""
        raise RuntimeError(
            "ptts is not installed or could not be loaded in this venv"
            f"{detail}. Install ptts==0.6.0; the Windows wheel needs a CPU "
            "with AVX2, FMA and F16C."
        )
    if np is None:
        raise RuntimeError("numpy is not installed in this venv")
    folder = model_dir()
    if not _looks_like_model(folder):
        raise RuntimeError(
            f"Phonon model not found in {folder}. Expected config.json, "
            "tokenizer.json, model.q8.gguf and default-voice.safetensors."
        )
    lang = language_code(language)
    key = (str(folder), lang, MODEL_QUANT)
    with _ENGINE_LOCK:
        if _ENGINE is None or _ENGINE_KEY != key:
            _ENGINE = ptts.TTS(str(folder), lang=lang, quant=MODEL_QUANT)
            _ENGINE_KEY = key
        return _ENGINE


def _resolve_voice(engine: Any, voice: Any) -> str | None:
    """Use a bundled voice when possible; otherwise fall back to the default."""
    name = str(voice or DEFAULT_VOICE).strip()
    voices = list(engine.voices)
    if name in voices:
        return name
    lowered = {item.casefold(): item for item in voices}
    if name.casefold() in lowered:
        return lowered[name.casefold()]
    if DEFAULT_VOICE in voices:
        return DEFAULT_VOICE
    if "default" in voices:
        return "default"
    return None


def play_stream(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: int | str = 0,
    *,
    lang: str = DEFAULT_LANGUAGE,
    cancel_event: threading.Event | None = None,
    on_start: Callable[[], None] | None = None,
) -> None:
    """Synthesize and speak at the same time. Call from a worker thread.

    ptts yields float32 PCM chunks as they are decoded; each is written to the
    sound card immediately. ``on_start`` runs in the playback thread when the
    first audio chunk is ready. Setting ``cancel_event`` stops both playback and
    the remaining generation as soon as the current chunk is handled.
    """
    if sd is None:
        raise RuntimeError("sounddevice is not installed in this venv")
    if np is None:
        raise RuntimeError("numpy is not installed in this venv")

    started = False
    with _SPEAK_LOCK:
        engine = _get_engine(lang)
        voice_name = _resolve_voice(engine, voice)
        engine.set_conditions({"duration_delta": _duration_delta(rate)})
        with engine.stream(text, voice=voice_name) as audio:
            # Raw int16 output matches the previous sounddevice path and is
            # accepted by MME, WASAPI and the other PortAudio backends.
            with sd.RawOutputStream(
                samplerate=engine.sample_rate, channels=1, dtype="int16"
            ) as output:
                for chunk in audio:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if not started:
                        started = True
                        if on_start is not None:
                            on_start()
                    pcm = np.asarray(chunk, dtype=np.float32).reshape(-1)
                    pcm = np.clip(pcm, -1.0, 1.0)
                    output.write((pcm * 32767.0).astype("<i2").tobytes())

    if cancel_event is not None and cancel_event.is_set():
        return
    if not started:
        raise RuntimeError("Phonon returned no audio")


def _wav_bytes(pcm: Any, sample_rate: int) -> bytes:
    """Pack float32 mono PCM into a 16-bit mono WAV in memory."""
    samples = np.asarray(pcm, dtype=np.float32).reshape(-1)
    samples = np.clip(samples, -1.0, 1.0)
    pcm16 = (samples * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm16.tobytes())
    return buffer.getvalue()


def synthesize(
    text: str,
    voice: str = DEFAULT_VOICE,
    rate: int | str = 0,
    *,
    lang: str = DEFAULT_LANGUAGE,
) -> bytes:
    """Synthesize ``text`` to 16-bit mono WAV bytes. Call from a worker thread."""
    if np is None:
        raise RuntimeError("numpy is not installed in this venv")
    with _SPEAK_LOCK:
        engine = _get_engine(lang)
        voice_name = _resolve_voice(engine, voice)
        engine.set_conditions({"duration_delta": _duration_delta(rate)})
        pcm = engine.synth(text, voice=voice_name)
    return _wav_bytes(pcm, engine.sample_rate)
