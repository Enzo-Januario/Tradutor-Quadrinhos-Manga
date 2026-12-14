# Manga Tradutor PT-BR

Extensão do Chrome + servidor Python local que traduz páginas de mangá em inglês
para português **direto no navegador**, trocando a imagem da página pela versão traduzida.

```
 Chrome (extensão)                         Backend local (FastAPI)
 ┌─────────────────────┐   imagem (POST)   ┌──────────────────────────────────────┐
 │ content.js acha as  │ ───────────────►  │ 1. OCR (EasyOCR) → linhas de texto    │
 │ páginas do mangá    │                   │ 2. agrupa linhas em balões            │
 │ background.js baixa │  ◄─────────────── │ 3. traduz (Google / Ollama / Claude)  │
 │ e troca o <img>     │   PNG traduzido   │ 4. apaga o texto original             │
 └─────────────────────┘                   │ 5. desenha o PT-BR ajustando a fonte  │
                                           └──────────────────────────────────────┘
```

## Jeito rápido (Windows)

Depois de instalar tudo (passos abaixo), dê dois cliques em **`backend/iniciar.bat`**.
Ele ativa o `.venv`, aplica a configuração recomendada e sobe o servidor.

## 1. Rodar o backend

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
```

Na primeira execução o EasyOCR baixa ~100 MB de modelos. Com GPU NVIDIA + PyTorch com CUDA
fica bem mais rápido (no CPU: ~4–8 s por página).

### Escolher o tradutor

| `TRANSLATOR` | Custo | Qualidade | Observação |
|---|---|---|---|
| `google` (padrão) | grátis | ok | Traduz balão por balão, sem contexto |
| `ollama` | grátis (local) | boa | `ollama pull qwen2.5:7b`; usa a página inteira como contexto |
| `claude` | pago | melhor | Precisa de `ANTHROPIC_API_KEY`; corrige erros de OCR pelo contexto |

```bash
# exemplo (PowerShell): $env:TRANSLATOR="ollama"; uvicorn main:app --port 8000
TRANSLATOR=ollama OLLAMA_MODEL=qwen2.5:7b uvicorn main:app --port 8000
TRANSLATOR=claude ANTHROPIC_API_KEY=sk-... uvicorn main:app --port 8000
```

Se o LLM falhar na página inteira, o servidor tenta de novo e depois traduz balão por balão;
só um balão que continuar falhando fica no original.

### Contexto e glossário (Ollama/Claude)

- **Contexto:** o servidor lembra as últimas 25 falas de cada capítulo e manda junto para o LLM,
  mantendo nomes, pronomes e tom consistentes entre páginas.
- **Glossário:** edite `backend/glossario.json` para fixar como nomes e termos são traduzidos.
  A seção `"*"` vale para tudo; uma seção com um pedaço da URL (ex.: `"one-piece"`) vale só
  para aquele mangá. Pode editar com o servidor ligado.

### Leitura com modelo de visão (mais precisa)

O EasyOCR acha o texto, mas erra pontuação e às vezes palavras. Com um modelo de visão, o
servidor recorta os balões, monta uma folha numerada e pede a transcrição (1 chamada por página).

| `READER` | Como | Observação |
|---|---|---|
| `ocr` (padrão) | — | Só EasyOCR, mais rápido |
| `ollama` | `ollama pull qwen2.5vl:7b` | Local e grátis; no CPU acrescenta ~30–90 s por página |
| `claude` | `ANTHROPIC_API_KEY` | Pago, rápido e muito preciso |

Outro modelo de visão: `$env:VISION_MODEL="qwen3-vl:8b"` (exige Ollama 0.12.7+).

### Leitura e tradução numa chamada só

Quando `OLLAMA_MODEL` e `VISION_MODEL` são o mesmo modelo (ex.: `qwen2.5vl:7b`), o servidor lê e
traduz cada página numa chamada só, e o modelo fica carregado na placa de vídeo sem trocar.
É a configuração mais rápida. `COMBINED=0` desliga. Com a leitura por visão ligada, o EasyOCR
só procura o texto numa imagem a 75% (`OCR_SCALE` muda isso).

### Modelo de tradução maior

`$env:OLLAMA_MODEL="qwen2.5:14b"` (~9 GB) traduz melhor que o 7b, mas é ~2× mais lento no CPU.

### Detector de balões (rede neural)

| Modo | Como ativar | O que é |
|---|---|---|
| Modelo pronto (padrão) | nada a fazer | RT-DETR-v2 [`ogkalu/comic-text-and-bubble-detector`](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) (Apache-2.0); baixa ~170 MB na 1ª vez |
| Seu modelo treinado | `$env:BALLOON_MODEL="models\best.pt"` + `pip install ultralytics` | YOLO-seg treinado com `treino/treinar_detector_baloes.ipynb` no Colab |
| Desligado | `$env:BALLOON_DETECTOR="off"` | Detecção pelo branco do balão (sem rede neural) |

Com detector, o tradutor junta os blocos de texto do mesmo balão, apaga todo o texto dentro dele
(inclusive o que o OCR não leu), centraliza a tradução, funciona com balões cortados pela borda
do painel e ignora "texto" que o OCR inventa no meio do desenho. Ajuste a sensibilidade com
`DETECTOR_THRESHOLD` (padrão 0.35). Se o detector não carregar, o servidor avisa e usa o modo sem rede neural.

### Visual do texto

- Fonte de quadrinhos **Comic Neue Bold** (licença OFL, em `backend/fonts/`), com traço engrossado.
- O texto acompanha o **formato do balão**: linhas curtas no topo e na base, longas no meio,
  centralizado na parte "de dentro" do balão (ignora o rabinho e a parte cortada pela borda).
- **Hifenização em português** (`pyphen`), só quando a palavra não cabe nem diminuindo a fonte.

### Fonte

Ele procura, nessa ordem: `FONT_PATH`, qualquer `.ttf/.otf` em `backend/fonts/`, Comic Sans Bold /
Arial Bold do Windows, Arial Bold do Mac, DejaVu Sans Bold do Linux.
Para ficar com cara de mangá, baixe uma fonte de quadrinhos com licença livre
(ex.: **Comic Neue Bold**, do Google Fonts) e coloque em `backend/fonts/`.

## 2. Instalar a extensão

1. Abra `chrome://extensions`
2. Ative o **Modo do desenvolvedor**
3. **Carregar sem compactação** → selecione a pasta `extension/`

## 3. Usar

- **Botão da extensão → "Traduzir esta página"**: traduz todas as páginas carregadas.
- **"Traduzir automaticamente ao rolar"**: traduz conforme você rola (só o que está perto da tela).
- **Clique direito numa imagem → "Traduzir esta imagem para PT-BR"**.
- **Alt + clique** numa página traduzida alterna entre original e traduzido.
- Contorno laranja = traduzindo; vermelho = erro (passe o mouse para ver o motivo).

Páginas iguais não são reprocessadas (cache no servidor).

## Limitações conhecidas (e ideias para evoluir)

- **Detecção de texto**: o EasyOCR é genérico. Às vezes perde letras isoladas ("I"), confunde
  "!" com "i" e pega onomatopeias. O tradutor com LLM corrige muita coisa pelo contexto.
  → Próximo passo natural: **treinar um segmentador de balões** (U-Net / YOLO-seg) com um
  dataset como o Manga109 e usar a máscara do balão para limpar e posicionar o texto.
- **Texto sobre arte** (fora de balão): usa `cv2.inpaint`, que é simples. Trocar por **LaMa**
  dá resultados muito melhores.
- **Sites que bloqueiam download direto** (checam o Referer): a extensão tenta pelo canvas, mas
  se a imagem for cross-origin sem CORS não tem como. Dá pra resolver com `declarativeNetRequest`
  adicionando o Referer certo.
- **Leitores em `<canvas>`** (alguns sites oficiais) não usam `<img>` e não são suportados.
