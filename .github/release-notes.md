Aplicativo desktop para Windows 10/11 (64 bits) que conversa com modelos de
linguagem locais no **Ollama** ou **xollama**, sem conta, chave de API ou
telemetria.

## Incluído neste pacote

- `main.exe` e runtime do PyInstaller.
- Modelo de fala **Phonon 40m multilingual** (Gradium, **CC BY-NC 4.0**).
- Catálogo de vozes Phonon (Gradium, **Apache 2.0**): 102 vozes em português,
  inglês, espanhol, francês e alemão.
- `LICENSE` (MIT) e `THIRD_PARTY_NOTICES.md`.

## Requisitos

- Windows 10 ou 11, 64 bits.
- Servidor **Ollama** ou **xollama** em `http://127.0.0.1:11434`.
- Pelo menos um modelo de chat instalado no servidor.

## Correções desta versão

- Textos de licença e redistribuição do modelo corrigidos.
- O downloader limita o catálogo às 102 vozes dos cinco idiomas do modelo.

## Observações

- O zip não contém `settings.ini`, conversas, anexos nem logs.
- A fala é totalmente offline e não usa a rede.
- O modelo de fala é para **uso não comercial**; as vozes são Apache 2.0 e o
  código é MIT.
- Código-fonte e instruções: https://github.com/blindkevin/interactive-ai-chat
