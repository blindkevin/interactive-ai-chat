# Avisos de terceiros

Este repositório contém apenas o código do Interactive AI Chat. O zip da
Release para Windows inclui o modelo de fala e as vozes; cada item mantém sua
própria licença, assim como as dependências de terceiros.

## Modelo de fala Phonon 40m multilingual

- Autor: Gradium
- Licença: **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0)
- Link: https://huggingface.co/gradium/phonon-40m-multilingual
- Uso neste projeto: síntese de voz offline local. O modelo **não** é
  versionado neste repositório; o zip da Release inclui uma cópia para uso não
  comercial. Quem compila a partir do código baixa o modelo com
  `python tools/download_models.py`.
- O uso comercial do modelo de fala não é permitido pela licença. Para uso
  comercial, substitua o modelo ou obtenha uma licença com o autor.

## Vozes Phonon

- Autor: Gradium
- Licença: **Apache 2.0**
- Link: https://huggingface.co/gradium/phonon-voices
- Uso neste projeto: catálogo de vozes do modelo Phonon. O zip da Release
  inclui as 102 vozes dos cinco idiomas suportados (pt, en, es, fr, de).

## Dependências Python

- **wxPython** — wxWindows Library Licence.
- **ptts** — MIT OR Apache-2.0.
- **numpy** — BSD-3-Clause.
- **sounddevice** — MIT.
- **PyInstaller** (apenas build) — GPL com exceção para executáveis.

Consulte os metadados de cada pacote instalado para o texto completo das
licenças.
