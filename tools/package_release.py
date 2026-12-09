#!/usr/bin/env python3
"""Cria o zip da Release a partir de _rebuild\\release\\main.dist.

Grava os caminhos internos com "/" (padrão ZIP). O `Compress-Archive` do
Windows PowerShell 5.1 usa "\\", o que confunde alguns extratores.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print("uso: package_release.py <pasta> <zip>", file=sys.stderr)
        return 2
    source = Path(sys.argv[1]).resolve()
    destination = Path(sys.argv[2]).resolve()
    if not source.is_dir():
        print(f"Pasta nao encontrada: {source}", file=sys.stderr)
        return 1

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()

    count = 0
    with zipfile.ZipFile(
        destination, "w", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(source).as_posix())
                count += 1

    size = destination.stat().st_size
    print(f"{count} arquivos, {size} bytes -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
