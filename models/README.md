# Modelo de fala offline

Esta pasta guarda o checkpoint do **Phonon 40m multilingual (Q8)** usado pela
fala offline do Interactive AI Chat. Os pesos **não fazem parte do
repositório**; o Git ignora tudo aqui, exceto este README. O zip da Release
para Windows inclui uma cópia do modelo e das vozes.

## Instalação recomendada

Na raiz do repositório, execute:

```powershell
python tools\download_models.py
```

O script baixa os arquivos oficiais do Hugging Face, cria o catálogo de vozes
e monta a pasta abaixo. Ele só usa a biblioteca padrão do Python, aceita
retomada e não precisa de token:

```text
models\phonon-40m-multilingual-q8\
    config.json
    tokenizer.json
    model.q8.gguf                 74.5 MB, Q8
    default-voice.safetensors     voz padrão do modelo
    voices\*.safetensors          102 vozes dos cinco idiomas do modelo
    voices\voices.json            metadados usados pela interface
```

Para conferir depois: `python tools\download_models.py --check`.

## Download manual

- Checkpoint oficial: https://huggingface.co/gradium/phonon-40m-multilingual
  - O repositório oficial é *gated* (login + aceite da licença). O script usa
    o espelho público https://huggingface.co/ldenoue/phonon-40m-multilingual,
    que tem os mesmos arquivos e SHA-256.
  - Baixe `config.json`, `tokenizer.json`, `model.q8.gguf` e
    `default-voice.safetensors`.
- Vozes: https://huggingface.co/gradium/phonon-voices
  - Baixe os arquivos de `voices/` e o `voices.jsonl`. O script acima já faz
    o download (apenas dos cinco idiomas do modelo) e renomeia cada arquivo
    para o nome da voz exibido no app.

O arquivo `model.q8.gguf` deve ter SHA-256:

```text
96fa067813244e0c6c5997b98ec2596b65ec8574b14916b48e97db056ff97e27
```

## Licenças e atribuição

- **Modelo Phonon 40m multilingual** — Gradium, **CC BY-NC 4.0**
  (não comercial). Texto: https://creativecommons.org/licenses/by-nc/4.0/
  - O repositório não inclui os pesos. O zip da Release para Windows inclui
    uma cópia para uso não comercial; quem roda a partir do código baixa com
    `python tools\download_models.py`.
  - Para uso comercial da fala, troque o modelo ou obtenha autorização.
- **Catálogo de vozes Phonon** — Gradium, **Apache 2.0**.
  https://huggingface.co/gradium/phonon-voices
- `ptts` (runtime) — MIT OR Apache-2.0. https://pypi.org/project/ptts/

## Vozes

O catálogo usado pelo app tem 102 vozes: 12 em português, 37 em inglês,
25 em espanhol, 15 em francês e 13 em alemão. Cada arquivo `.safetensors` tem
256.136 bytes. O Hugging Face pode listar vozes em outros idiomas; o script
baixa apenas essas cinco, que são as que o modelo fala. O nome do arquivo (sem
extensão) é o nome mostrado no app, na aba Settings.

Para adicionar uma voz própria, copie o `.safetensors` para `voices\` e
reinicie o app. Vozes fora do catálogo aparecem sem o idioma ao lado do nome.
