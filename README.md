# Interactive AI Chat

Chat desktop para Windows que conversa com **modelos de linguagem executados
localmente** no xollama ou no Ollama (mesma API, porta `11434`). As
conversas, a memória, as configurações e a voz ficam no seu computador: não há
conta, chave de API, telemetria nem envio de mensagens para a nuvem.

A interface usa wxPython nativo, com suporte a leitores de tela, streaming de
respostas, imagens para modelos com visão, memória de conversas longas e fala
offline com o modelo **Phonon 40m multilingual**.

## Recursos

- Conversa com qualquer modelo de chat disponível no xollama/Ollama local.
- Respostas em streaming, com botão **Stop** e retomada por nova pergunta.
- Várias conversas, janelas independentes e título automático pela primeira
  mensagem.
- Prompt de sistema por conversa (persona, cenário, regras de roleplay).
- Memória em camadas: resumo rolante, busca por palavra-chave (SQLite FTS5) e
  janela de mensagens recentes.
- Anexos de imagem para modelos com capacidade `vision`.
- Ajuste opcional de seis parâmetros de amostragem (`top_p`, `top_k`,
  `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`).
- Fala **offline** com 102 vozes nos cinco idiomas do modelo (português,
  inglês, espanhol, francês e alemão), incluindo fala automática das respostas.
- Acessibilidade: nomes, descrições e atalhos de teclado para leitores de tela.
- Dados em SQLite no próprio computador; fácil de fazer backup ou apagar.

## Requisitos

- Windows 10 ou 11, 64 bits.
- Python **3.13** (recomendado) ou 3.11+ com wheel disponível para as
  dependências. O projeto foi testado com Python 3.13.14.
- xollama **ou** Ollama instalado e em execução em `http://127.0.0.1:11434`.
- Pelo menos um modelo de chat baixado no servidor. O modelo de linguagem não
  vem com este projeto; use a interface ou a CLI do xollama/Ollama para baixá-lo.
- Para a fala offline: processador com **AVX2, FMA e F16C** (requisito da wheel
  do `ptts` no Windows). A síntese roda na CPU.
- Espaço em disco: cerca de 100 MB para o modelo de fala e as vozes, além do
  espaço dos modelos de linguagem.
- Memória RAM/VRAM suficiente para o modelo de chat escolhido. Contextos
  grandes (por exemplo, 64.000 tokens) usam bem mais memória.

## Instalação a partir do código

```powershell
git clone https://github.com/blindkevin/interactive-ai-chat.git
cd interactive-ai-chat

py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Baixa o modelo de fala offline (cerca de 100 MB)
python tools\download_models.py

# Abre o aplicativo
python main.py
```

Se a ativação do PowerShell for bloqueada pela política de execução, use os
executáveis da venv diretamente:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tools\download_models.py
.\.venv\Scripts\python.exe main.py
```

Também é possível iniciar com `start_chatbot.bat`. O script procura a venv em
`.venv\`, `venv\` ou `..\venv\`, nessa ordem.

## Modelo de fala (Phonon)

O repositório **não inclui** os pesos do modelo de fala, o `settings.ini` nem
o banco de conversas. O zip da Release para Windows já inclui o modelo; para
rodar a partir do código, baixe-o separadamente:

- **Opção recomendada — script:**

  ```powershell
  python tools\download_models.py
  ```

  O script baixa os arquivos oficiais, monta o catálogo de vozes e cria:

  ```text
  models\phonon-40m-multilingual-q8\
      config.json
      tokenizer.json
      model.q8.gguf
      default-voice.safetensors
      voices\*.safetensors
      voices\voices.json
  ```

  Para conferir a instalação: `python tools\download_models.py --check`.

- **Link oficial do modelo:**
  https://huggingface.co/gradium/phonon-40m-multilingual
- **Espelho público usado pelo script:**
  https://huggingface.co/ldenoue/phonon-40m-multilingual
- **Link oficial das vozes:**
  https://huggingface.co/gradium/phonon-voices
- O catálogo do Hugging Face pode ter vozes em outros idiomas; o script baixa
  apenas as dos cinco idiomas do modelo (`pt`, `en`, `es`, `fr`, `de`).

> O repositório oficial do modelo é *gated*: exige login e aceite da licença.
> Para o download automático funcionar sem conta, o script usa o espelho
> público `ldenoue/phonon-40m-multilingual` e confere o SHA-256 de cada arquivo.
> A atribuição e a licença continuam sendo de Gradium.

O `model.q8.gguf` tem 74.553.568 bytes e SHA-256:

```text
96fa067813244e0c6c5997b98ec2596b65ec8574b14916b48e97db056ff97e27
```

### Licenças do modelo e das vozes

- Modelo Phonon 40m multilingual — Gradium, **CC BY-NC 4.0** (não comercial).
  O repositório não inclui os pesos; o zip da Release para Windows já vem com
  eles para uso não comercial. Quem roda a partir do código baixa o modelo com
  `python tools\download_models.py`.
- Vozes Phonon — Gradium, **Apache 2.0**.
- O código deste projeto é **MIT** (veja `LICENSE`).
- Consulte `models/README.md` e `THIRD_PARTY_NOTICES.md` para atribuição e
  termos completos.

> Para uso comercial da fala, troque o modelo por um com licença compatível ou
> obtenha autorização do autor. A licença MIT cobre o código, não os pesos.

## Primeiro uso

1. Abra o xollama (ou o Ollama) e deixe o servidor em `127.0.0.1:11434`.
2. Abra o Interactive AI Chat e vá à aba **Settings**.
3. Clique em **Refresh models** (`Alt+R`) e escolha um modelo de chat.
4. Clique em **Test connection** (`Alt+T`).
5. Ajuste o contexto e os demais parâmetros conforme a memória da máquina.
6. Volte à aba **Chat**, escreva e envie.

Na primeira resposta, o app carrega o modelo em segundo plano usando o
`num_ctx` configurado. Um modelo grande com contexto alto pode levar alguns
minutos para ficar pronto; a primeira mensagem **espera** esse carregamento
(com o status `Loading ...`) em vez de estourar em 120 segundos. O app
também tenta novamente se o servidor ainda estiver iniciando. Você pode parar
a espera pelo botão **Stop**.

## Configurações principais

Os rótulos da interface estão em inglês; a tabela explica cada um.

| Opção na interface | O que faz |
|---|---|
| **Host** / **Port (Ollama default: 11434)** | Endereço do servidor (xollama ou Ollama). O padrão é `127.0.0.1:11434`. |
| **Model** | Modelo de chat que escreve as respostas. |
| **Temperature** | `0` = previsível; `2` = criativo/aleatório. |
| **Max tokens (num_predict)** | Limite de tamanho da resposta. |
| **Context size (num_ctx)** | Janela máxima de tokens. Mais contexto usa mais memória. |
| **Keep chat model loaded** | Tempo de permanência na memória após a resposta. “Always” evita recarregar, mas consome mais memória. |
| **Model thinking** | Envia `think: true`. O raciocínio nunca é exibido, salvo ou falado; só a resposta final é usada. |
| **Model behavior (sampling)** | Seis overrides opcionais. Valores vazios usam o padrão do modelo; o app só envia nomes aceitos pelo servidor e valida as faixas. |
| **Recent messages** | Quantidade de mensagens recentes enviadas literalmente. |
| **Earlier detail excerpts** | Quantos trechos antigos são recuperados por palavra-chave. |
| **Rolling summary** | Resume mensagens antigas em segundo plano para economizar contexto. |
| **Speech language** | `pt`, `en`, `es`, `fr` ou `de`. |
| **Speech voice** | Uma das 102 vozes offline dos cinco idiomas do modelo, agrupadas por idioma. `default (model)` usa a voz do próprio checkpoint. |
| **Speech rate (%)** | `-100%` mais lento, `+100%` mais rápido, `0%` normal. |
| **Automatic speech** | Lê cada resposta concluída com a voz, o idioma e a velocidade escolhidos. |

As configurações são salvas automaticamente em `settings.ini`. A aba rola
verticalmente em janelas pequenas e cada campo tem descrição para leitores de
tela.

## Atalhos e menu de contexto

- **Tab / Shift+Tab** percorre os controles na ordem de leitura.
- **Enter** envia; **Shift+Enter** quebra linha; **Ctrl+Enter** também envia.
- **Alt+S** envia, **Alt+T** para geração/fala (ou testa a conexão em
  Settings), **Alt+R** atualiza os modelos.
- **Menu** ou **Shift+F10** abre o menu de contexto.
- Na lista de conversas: **New chat**, **Open in separate window**,
  **Rename...** e **Delete**.
- Na lista de mensagens: **Attach image...**, **Remove selected image**,
  **Speak selected message**, **Stop speech**, **Copy selected message**,
  **Edit selected message**, **Regenerate last answer** e
  **Delete selected message**.
- **New chat** e **Delete** (conversa) ficam apenas no menu de contexto;
  **Regenerate last answer** e **Delete selected message** também.

## Conversas longas e memória

O histórico completo fica no SQLite, mas apenas uma seleção limitada é enviada
a cada turno:

```text
prompt de sistema
resumo da conversa + trechos antigos encontrados por palavra-chave
últimas N mensagens
pergunta atual
```

Se o contexto passar do limite, o app descarta primeiro os trechos antigos,
depois o resumo e por fim as mensagens mais antigas, preservando o prompt de
sistema e a pergunta atual. O raciocínio interno (`<think>`) é removido antes de
salvar, indexar, resumir, recuperar ou falar.

## Imagens

- Use **Attach image...** no menu de mensagens para escolher PNG, JPG/JPEG,
  WebP ou GIF (até 4 imagens de 12 MB cada).
- O modelo precisa reportar a capacidade `vision`; caso contrário, a opção fica
  desabilitada.
- As imagens são copiadas para `attachments/` e referenciadas no SQLite. Os
  bytes não entram no texto da mensagem nem no índice de busca.
- Imagens recentes são reenviadas em perguntas de acompanhamento e ao regenerar
  uma resposta.
- Mensagens e conversas excluídas removem os arquivos que não são mais usados.

## Dados e privacidade

Arquivos criados ao lado do `main.py` (no código) ou do `main.exe` (build):

```text
settings.ini          configurações
chatbot.sqlite3       conversas, mensagens, memória e índice de busca
chatbot.sqlite3-wal   journal do SQLite (quando ativo)
attachments\          imagens anexadas
chatbot.log           diagnóstico de inicialização/erro (sem texto das mensagens)
```

- Nada disso é enviado para a internet. O app só fala com o host/porta
  configurado do servidor (xollama ou Ollama).
- A fala é local: `ptts` + Phonon não usam rede nem ffmpeg.
- Para backup, feche o app e copie `settings.ini`, `chatbot.sqlite3` (e os
  arquivos `-wal`/`-shm`, se existirem) e `attachments\`.
- Para começar do zero, feche o app e apague esses arquivos/pastas.
- O `.gitignore` já impede que dados pessoais e modelos sejam commitados.

## Gerar o executável

Instale as dependências de build:

```powershell
python -m pip install -r requirements-dev.txt
```

Depois execute:

```powershell
build_exe.bat
```

O resultado fica em `_rebuild\main.dist`:

```text
main.exe
_internal\        runtime do PyInstaller
models\           modelo de fala (copiado do projeto)
settings.ini      preservado de builds anteriores
chatbot.sqlite3   preservado de builds anteriores
attachments\      preservado de builds anteriores
```

O script move o modelo para o lado do `main.exe`, inclui as DLLs nativas do
`ptts`/PortAudio e preserva configurações, conversas e anexos ao reconstruir.
A pasta `_rebuild\` é ignorada pelo Git.

### Pacote para distribuir (sem dados pessoais)

```powershell
build_exe.bat release
```

Esse modo gera `_rebuild\release\main.dist` e o zip
`_rebuild\release\InteractiveAIChat-win64.zip`. Ele **não** copia
`settings.ini`, `chatbot.sqlite3`, `attachments\` nem `chatbot.log`, e inclui
o modelo de fala, `LICENSE` e `THIRD_PARTY_NOTICES.md`. Use esse zip em
Releases; nunca compacte o `main.dist` normal, que contém suas conversas.

## Solução de problemas

**“Could not connect to ...”**
- Confirme que o xollama (ou o Ollama) está aberto e escutando em `127.0.0.1:11434`.
- Use **Test connection** em Settings.
- Se o servidor usa outra porta, ajuste **Port (Ollama default: 11434)**.

**A primeira resposta demora muito**
- É o carregamento frio do modelo de linguagem. O app espera e mostra
  “Loading ...”; contextos menores carregam mais rápido.
- Reduza **Context size (num_ctx)** se a máquina tiver pouca RAM/VRAM.
- **Keep chat model loaded** evita recarregar entre respostas.

**“Model missing” / nenhuma voz**
- Rode `python tools\download_models.py` e confira
  `models\phonon-40m-multilingual-q8\model.q8.gguf`.
- Use `python tools\download_models.py --check`.

**Erro ao importar/carregar o `ptts`**
- Confirme Python 64 bits e uma CPU com AVX2/FMA/F16C.
- Reinstale as dependências: `python -m pip install -r requirements.txt`.

**Imagem não anexa**
- O modelo selecionado precisa reportar `vision`. Atualize os modelos e veja
  **Model capabilities**.
- Alguns projetores de imagem não são suportados pelo motor do servidor; nesse
  caso, escolha outro modelo ou atualize o xollama/Ollama.

**Lista de vozes vazia ou com menos vozes**
- Verifique `voices\*.safetensors` e `voices\voices.json`.
- Para adicionar uma voz, copie o `.safetensors` para `voices\` e reinicie.

## Estrutura do projeto

```text
main.py              janela principal, abas, menus e janelas de conversa
chat_panel.py        lista de mensagens, editor, imagens, streaming, fala
config.py            leitura/gravação de settings.ini e migrações
db.py                SQLite, FTS5, anexos e resumos
memory.py            montagem do contexto, imagens e resumo rolante
ollama_client.py     cliente de /api/tags, /api/show, /api/ps, /api/chat etc.
sampling.py          validação e sondagem dos parâmetros de amostragem
speech.py            fala offline com ptts/Phonon e sounddevice
capabilities.py      detecção de visão/fala/vozes do modelo
a11y.py              nomes, descrições, foco e anúncios acessíveis
paths.py             dados persistentes no código e no executável
text_utils.py        filtro de raciocínio <think>
debuglog.py          log de diagnóstico
models\              modelo de fala (ignorado pelo Git)
tools\               downloader do modelo e empacotamento do release
.github\workflows\   build e Release automáticos no GitHub Actions
.github\release-notes.md  texto usado nas notas da Release
build_exe.bat        build PyInstaller (local e release)
start_chatbot.bat    inicialização pela venv
```

## Licença

O código está sob a licença **MIT** (`LICENSE`). O modelo de fala e as vozes
têm licenças próprias, descritas em `THIRD_PARTY_NOTICES.md` e
`models/README.md`. A licença MIT não se aplica aos pesos do modelo.

## Para mantenedores

Antes de publicar, confirme que o Git **não** está rastreando:

- `models/` (exceto `models/README.md`)
- `settings.ini`
- `chatbot.sqlite3` e arquivos `-wal`/`-shm`
- `attachments/`
- `chatbot.log`
- `_rebuild/`, `__pycache__/` e venvs

O `.gitignore` já cobre esses itens. Para distribuir o programa, rode
`build_exe.bat release` (que remove dados pessoais) e anexe
`_rebuild\release\InteractiveAIChat-win64.zip` a uma Release, sem commitar o
build.

### Publicar uma atualização

Depois de alterar o código ou os textos:

```powershell
git add -A
git commit -m "Descrição da mudança"
git push origin main
```

Para gerar uma nova Release, crie e envie uma tag nova:

```powershell
git tag v1.0.1
git push origin v1.0.1
```

Antes de criar a tag, ajuste `.github/release-notes.md` com o que mudou nesta
versão; esse é o texto que aparece na Release.

O workflow `.github/workflows/release.yml` roda sozinho no GitHub Actions:
instala as dependências, baixa o modelo, roda `build_exe.bat release`, cria a
Release com o texto de `.github/release-notes.md` e anexa
`InteractiveAIChat-win64.zip`. O `GITHUB_TOKEN` do Actions já é usado
automaticamente.

Se o token do Actions não tiver permissão de escrita, ajuste em
**Settings → Actions → General → Workflow permissions** para
**Read and write permissions**.

Para publicar sem criar tag nova, use **Actions → Release → Run workflow** e
informe a tag. O workflow só cria a Release se ela ainda não existir; o asset é
sempre atualizado.

As Releases ficam em
`https://github.com/blindkevin/interactive-ai-chat/releases`; `.../latest`
aponta para a versão mais recente. O zip inclui o modelo Phonon (CC BY-NC 4.0,
uso não comercial) e as vozes (Apache 2.0).
