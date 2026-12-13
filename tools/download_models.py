#!/usr/bin/env python3
"""Baixa o modelo de fala offline (Phonon) usado pelo Interactive AI Chat.

O repositório não inclui os pesos do modelo. Este script baixa os arquivos
oficiais do Hugging Face e monta a pasta esperada pelo aplicativo:

    models/phonon-40m-multilingual-q8/
        config.json
        tokenizer.json
        model.q8.gguf
        default-voice.safetensors
        voices/*.safetensors
        voices/voices.json

O catálogo de vozes do Hugging Face pode listar outros idiomas; o script baixa
apenas pt, en, es, fr e de, que são os idiomas que o modelo Phonon fala.

Só usa a biblioteca padrão do Python; não precisa de huggingface_hub, token,
conta ou ffmpeg. Uso:

    python tools/download_models.py
    python tools/download_models.py --check
    python tools/download_models.py --force
    python tools/download_models.py --skip-voices

Licenças: modelo Phonon 40m multilingual, CC BY-NC 4.0 (Gradium); catálogo de
vozes Phonon, Apache 2.0. Veja models/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib import error, parse, request

HF = "https://huggingface.co"
# O repositório oficial gradium/phonon-40m-multilingual é "gated" (exige login
# e aceite da licença). Este espelho público tem os mesmos arquivos e o mesmo
# SHA-256; a atribuição e a licença continuam sendo de Gradium.
MODEL_REPO = "ldenoue/phonon-40m-multilingual"
VOICES_REPO = "gradium/phonon-voices"
VOICE_FILE_SIZE = 256_136
# O checkpoint Phonon 40m multilingual foi treinado para estes cinco idiomas.
# Vozes de outros idiomas existem no catálogo do Hugging Face, mas não são
# baixadas porque o modelo não as fala.
VOICE_LANGUAGES = frozenset({"pt", "en", "es", "fr", "de"})
MODEL_SHA256 = {
    "config.json": "e312ab694d5ec1f79ccea520a2eeec989969ce07e9b4189ae7e9ad8e035ef82e",
    "tokenizer.json": "a5e8c6060bf927ed367314f21355148fdf4acff6fadb94e49c86bc7182449433",
    "default-voice.safetensors": "dc537478eaadc1a5257fcda2e3501ab81e14c111a5d95a5838f350db2afd0f1a",
    "model.q8.gguf": "96fa067813244e0c6c5997b98ec2596b65ec8574b14916b48e97db056ff97e27",
}
MODEL_FILES = (
    "config.json",
    "tokenizer.json",
    "model.q8.gguf",
    "default-voice.safetensors",
)
USER_AGENT = "InteractiveAIChat-model-downloader/1.0"
CHUNK = 1024 * 1024
INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def default_models_dir() -> Path:
    return repo_root() / "models" / "phonon-40m-multilingual-q8"


def model_url(filename: str) -> str:
    return f"{HF}/{MODEL_REPO}/resolve/main/{parse.quote(filename)}?download=true"


def voices_api_url() -> str:
    return f"{HF}/api/models/{VOICES_REPO}/tree/main/voices"


def voices_manifest_url() -> str:
    return f"{HF}/{VOICES_REPO}/resolve/main/voices.jsonl"


def human_size(value: int | None) -> str:
    if value is None:
        return "tamanho desconhecido"
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{value} B"


def open_url(url: str, *, headers: dict[str, str] | None = None):
    merged = {"User-Agent": USER_AGENT}
    if headers:
        merged.update(headers)
    req = request.Request(url, headers=merged)
    return request.urlopen(req, timeout=120)


def remote_size(url: str) -> int | None:
    try:
        req = request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
        )
        with request.urlopen(req, timeout=60) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length is not None else None
    except (error.URLError, ValueError, TimeoutError):
        return None


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path: Path, expected_size: int | None, expected_sha: str | None) -> bool:
    if not path.is_file():
        return False
    if expected_size is not None and path.stat().st_size != expected_size:
        return False
    if expected_sha is not None and sha256(path) != expected_sha:
        return False
    return True


def download(
    url: str,
    destination: Path,
    *,
    expected_size: int | None = None,
    expected_sha: str | None = None,
    force: bool = False,
) -> None:
    """Baixa ``url`` para ``destination`` com retomada simples por Range."""
    destination.parent.mkdir(parents=True, exist_ok=True)

    if expected_size is None:
        expected_size = remote_size(url)

    if not force and verify(destination, expected_size, expected_sha):
        print(f"  = {destination.name} ({human_size(destination.stat().st_size)})")
        return

    if force:
        expected_size = remote_size(url) or expected_size

    part = destination.with_name(destination.name + ".part")
    if force and part.exists():
        part.unlink()

    start = part.stat().st_size if part.exists() else 0
    if expected_size is not None and start > expected_size:
        part.unlink()
        start = 0
    headers = {"Accept-Encoding": "identity"}
    if start:
        headers["Range"] = f"bytes={start}-"
        print(f"  ... retomando {destination.name} em {human_size(start)}")

    try:
        with open_url(url, headers=headers) as response:
            if start and response.status != 206:
                start = 0
            total = expected_size
            if total is None:
                length = response.headers.get("Content-Length")
                total = start + int(length) if length is not None else None
            mode = "ab" if start else "wb"
            done = start
            last_report = 0.0
            with part.open(mode) as handle:
                while True:
                    block = response.read(CHUNK)
                    if not block:
                        break
                    handle.write(block)
                    done += len(block)
                    now = time.monotonic()
                    if now - last_report >= 1.0:
                        last_report = now
                        if total:
                            percent = done * 100 / total
                            print(
                                f"\r  ... {destination.name}: "
                                f"{percent:5.1f}% ({human_size(done)} de {human_size(total)})",
                                end="",
                                flush=True,
                            )
                        else:
                            print(
                                f"\r  ... {destination.name}: {human_size(done)}",
                                end="",
                                flush=True,
                            )
            print()
    except error.HTTPError as exc:
        raise SystemExit(
            f"Falha ao baixar {url}: HTTP {exc.code}. "
            "Veja o link manual em models/README.md."
        ) from exc
    except error.URLError as exc:
        raise SystemExit(
            f"Falha de rede ao baixar {url}: {exc.reason}. "
            "Veja o link manual em models/README.md."
        ) from exc

    if expected_size is not None and part.stat().st_size != expected_size:
        raise SystemExit(
            f"Download incompleto de {destination.name}: "
            f"{part.stat().st_size} de {expected_size} bytes."
        )
    if expected_sha is not None:
        actual = sha256(part)
        if actual != expected_sha:
            raise SystemExit(
                f"SHA-256 inesperado para {destination.name}: {actual}. "
                "Apague o arquivo e tente novamente."
            )
    part.replace(destination)
    print(f"  + {destination.name} ({human_size(destination.stat().st_size)})")


def safe_voice_name(name: str, voice_id: str, used: set[str]) -> str:
    cleaned = INVALID_NAME_CHARS.sub("_", str(name or "")).strip().strip(".")
    if not cleaned:
        cleaned = voice_id
    candidate = cleaned
    counter = 2
    while candidate.casefold() in used:
        candidate = f"{cleaned} ({counter})"
        counter += 1
    used.add(candidate.casefold())
    return candidate


def load_voice_metadata() -> dict[str, dict]:
    with open_url(voices_manifest_url()) as response:
        text = response.read().decode("utf-8")
    metadata: dict[str, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        filename = str(row.get("filename") or "").strip()
        if filename:
            metadata[filename] = row
    return metadata


def list_voice_files() -> list[dict]:
    with open_url(voices_api_url()) as response:
        rows = json.loads(response.read().decode("utf-8"))
    return [row for row in rows if isinstance(row, dict) and row.get("path")]


def download_voices(target: Path, *, force: bool) -> int:
    print("Catálogo de vozes Phonon (Apache 2.0):")
    try:
        files = list_voice_files()
        metadata = load_voice_metadata()
    except (error.URLError, ValueError) as exc:
        raise SystemExit(
            f"Não foi possível listar as vozes em {HF}/{VOICES_REPO}: {exc}"
        ) from exc

    voices_dir = target / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    catalog: list[dict] = []
    failures = 0
    skipped = 0

    for row in files:
        remote_path = str(row["path"])
        if not remote_path.lower().endswith(".safetensors"):
            continue
        info = metadata.get(remote_path, {})
        language = str(info.get("language") or "").strip().lower()
        if language and language not in VOICE_LANGUAGES:
            skipped += 1
            continue
        voice_id = str(
            info.get("voice_id") or Path(remote_path).stem
        ).strip()
        display_name = safe_voice_name(
            str(info.get("name") or voice_id), voice_id, used
        )
        local_name = display_name + ".safetensors"
        url = f"{HF}/{VOICES_REPO}/resolve/main/{parse.quote(remote_path)}?download=true"
        destination = voices_dir / local_name
        expected = row.get("size")
        expected_size = int(expected) if expected else VOICE_FILE_SIZE
        try:
            download(
                url,
                destination,
                expected_size=expected_size,
                force=force,
            )
        except SystemExit as exc:
            failures += 1
            print(f"  ! {local_name}: {exc}", file=sys.stderr)
            continue
        catalog.append(
            {
                "file": local_name,
                "name": display_name,
                "voice_id": voice_id,
                "language": language,
                "locale": str(info.get("locale") or ""),
                "gender": str(info.get("gender") or ""),
                "age": str(info.get("age") or ""),
                "description": str(info.get("description") or ""),
            }
        )

    if skipped:
        print(
            f"  {skipped} voz(es) de outros idiomas ignoradas; o modelo fala "
            f"{', '.join(sorted(VOICE_LANGUAGES))}."
        )

    if failures:
        raise SystemExit(
            f"{failures} voz(es) não foram baixadas. Rode o script de novo; "
            "os arquivos já completos são mantidos."
        )

    manifest = voices_dir / "voices.json"
    manifest.write_text(
        json.dumps(catalog, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"  + voices.json ({len(catalog)} vozes)")
    return len(catalog)


def check_target(target: Path) -> int:
    problems: list[str] = []
    for filename in MODEL_FILES:
        path = target / filename
        expected_sha = MODEL_SHA256.get(filename)
        if not verify(path, None, expected_sha):
            problems.append(f"faltando ou inválido: {filename}")
    voices_dir = target / "voices"
    voices = list(voices_dir.glob("*.safetensors")) if voices_dir.is_dir() else []
    manifest = voices_dir / "voices.json"
    if not voices:
        problems.append("nenhuma voz encontrada em voices/")
    if not manifest.is_file():
        problems.append("voices/voices.json não encontrado")
    if problems:
        for problem in problems:
            print(f"  ! {problem}")
        print("Rode: python tools/download_models.py")
        return 1
    print(f"OK: modelo completo em {target}")
    print(f"    {len(voices)} arquivos de voz; voices.json presente.")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Baixa o modelo de fala offline do Interactive AI Chat."
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_models_dir(),
        help="pasta de destino (padrão: models/phonon-40m-multilingual-q8)",
    )
    parser.add_argument(
        "--skip-voices",
        action="store_true",
        help="baixa apenas o checkpoint, sem o catálogo de vozes",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="baixa de novo mesmo que os arquivos já existam",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="apenas verifica a instalação, sem baixar nada",
    )
    args = parser.parse_args()

    target = args.models_dir.resolve()
    if args.check:
        return check_target(target)

    print("Interactive AI Chat - download do modelo de fala offline")
    print(f"Destino: {target}")
    print()

    print("Checkpoint Phonon 40m multilingual (CC BY-NC 4.0):")
    for filename in MODEL_FILES:
        download(
            model_url(filename),
            target / filename,
            expected_sha=MODEL_SHA256.get(filename),
            force=args.force,
        )

    if not args.skip_voices:
        print()
        count = download_voices(target, force=args.force)
        print(f"Vozes instaladas: {count}")

    print()
    print("Pronto. Abra o app e escolha a voz em Configurações.")
    print("Licenças: modelo CC BY-NC 4.0 (Gradium); vozes Apache 2.0.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelado.")
        raise SystemExit(130) from None
