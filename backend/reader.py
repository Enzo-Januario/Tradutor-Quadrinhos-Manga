"""Leitura do texto dos balões com um modelo de visão (bem mais preciso que o EasyOCR em
pontuação e palavras difíceis). O EasyOCR continua sendo usado para ACHAR o texto; o modelo
de visão só relê o que está dentro de cada balão.

Escolha com READER:
  READER=ocr     -> só EasyOCR (padrão, mais rápido)
  READER=ollama  -> modelo de visão local (VISION_MODEL, padrão qwen2.5vl:7b)
  READER=claude  -> API da Anthropic (pago; usa CLAUDE_MODEL e ANTHROPIC_API_KEY)

Todos os balões da página vão numa "folha" só, com os recortes numerados: 1 chamada por página.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re

import numpy as np
from PIL import Image, ImageDraw

log = logging.getLogger("tradutor")

PROMPT = (
    "A imagem tem recortes de balões de mangá/quadrinhos em inglês. Cada recorte tem um número "
    "em vermelho à esquerda: [1], [2]... Transcreva EXATAMENTE o texto em inglês de cada recorte, "
    "juntando as linhas numa frase só e mantendo a pontuação (reticências ..., !, ?, travessões). "
    "Não traduza e não invente texto. "
    "Leitura aproximada feita por OCR, só para ajudar (pode ter erros): {hints}. "
    'Responda APENAS com JSON no formato {{"textos": {{"1": "...", "2": "..."}}}}. '
    'Se um recorte não tiver texto legível, use "".'
)

PROMPT_COMBINED = (
    "A imagem tem recortes de balões de mangá/quadrinhos em inglês. Cada recorte tem um número "
    "em vermelho à esquerda: [1], [2]... Para cada recorte: "
    "(1) en: transcreva EXATAMENTE o texto em inglês, juntando as linhas numa frase só e mantendo "
    "a pontuação (reticências ..., !, ?); "
    "(2) pt: traduza para o português do Brasil de forma natural e coloquial, como numa boa "
    "scanlation brasileira, mantendo o tom do personagem e concisa para caber no balão. "
    "Os recortes estão em ordem de leitura e são da mesma página: use os vizinhos como contexto. "
    'Traduza o SENTIDO, não palavra por palavra, como um tradutor profissional de mangá faria. Exemplos: "As I do for you." -> "Assim como eu por você."; "One cannot exist without the other." -> "Um não pode existir sem o outro."; "That\'s what I believe." -> "É nisso que eu acredito."; "I\'m counting on you!" -> "Conto com você!"; "No way!" -> "De jeito nenhum!". Uma fala pode continuar de um balão para o próximo (ex.: "Everything would be fine if..." / "...everyone felt like you."): traduza cada pedaço de forma que a frase faça sentido junta, mantendo as reticências. '
    "{extras}"
    "Leitura aproximada feita por OCR, só para ajudar (pode ter erros): {hints}. "
    'Responda APENAS com JSON no formato {{"baloes": {{"1": {{"en": "...", "pt": "..."}}}}}}, '
    "com um item para cada número. "
    'Se um recorte não tiver texto legível, use "" nos dois campos.'
)


def _extras(context: dict | None) -> str:
    """Glossário, notas de personagem e falas anteriores, no formato do prompt combinado."""
    if not context:
        return ""
    parts = []
    if context.get("glossary"):
        parts.append(
            "Glossário obrigatório (use exatamente estas traduções): "
            + json.dumps(context["glossary"], ensure_ascii=False) + ". "
        )
    if context.get("notes"):
        parts.append(
            "Notas sobre os personagens (use para concordância de gênero e número): "
            + " ".join(context["notes"]) + " "
        )
    if context.get("previous"):
        prev = [{"en": en, "pt": pt} for en, pt in context["previous"]]
        parts.append(
            "Falas anteriores do capítulo, já traduzidas (só contexto, NÃO traduza de novo): "
            + json.dumps(prev, ensure_ascii=False) + ". "
        )
    return "".join(parts)


LABEL_W = 80  # largura da coluna do número
GAP = 16
TARGET_LINE_H = 30  # escala os recortes para letras de ~30 px (bom para modelos de visão)


def _crop_box(b, W: int, H: int) -> tuple[int, int, int, int]:
    if "rect" in b.meta and not b.meta.get("block"):  # bloco: recorta só o texto dele
        x, y, w, h = b.meta["rect"]
        x0, y0, x1, y1 = x, y, x + w, y + h
    else:
        # bloco/texto solto: margem maior em cima e embaixo, pra pegar reticências que o OCR
        # não marcou como linha (ex.: "BUT" com "..." embaixo)
        x0, y0, x1, y1 = b.box
        pad, vpad = int(b.line_h * 0.6), int(b.line_h * 0.8)
        x0, y0, x1, y1 = x0 - pad, y0 - vpad, x1 + pad, y1 + vpad
        if b.meta.get("limits"):  # bloco: não deixa o recorte pegar o texto do bloco vizinho
            lx0, ly0, lx1, ly1 = b.meta["limits"]
            x0, y0, x1, y1 = max(x0, int(lx0)), max(y0, int(ly0)), min(x1, int(lx1)), min(y1, int(ly1))
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def build_sheets(img: np.ndarray, bubbles, max_w: int = 900, max_h: int = 1800):
    """Monta folhas com os recortes numerados. Devolve [(números, imagem), ...]."""
    from pipeline import load_font

    H, W = img.shape[:2]
    items = []
    for i, b in enumerate(bubbles, 1):
        x0, y0, x1, y1 = _crop_box(b, W, H)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crop = Image.fromarray(img[y0:y1, x0:x1])
        scale = float(np.clip(TARGET_LINE_H / max(b.line_h, 1), 0.5, 3.0))
        nw, nh = crop.width * scale, crop.height * scale
        if nw > max_w - LABEL_W:
            f = (max_w - LABEL_W) / nw
            nw, nh = nw * f, nh * f
        items.append((i, crop.resize((max(1, int(nw)), max(1, int(nh))), Image.LANCZOS)))

    groups, cur, cur_h = [], [], 0
    for i, crop in items:
        h = crop.height + GAP
        if cur and cur_h + h > max_h:
            groups.append(cur)
            cur, cur_h = [], 0
        cur.append((i, crop))
        cur_h += h
    if cur:
        groups.append(cur)

    font = load_font(26)
    sheets = []
    for group in groups:
        sw = LABEL_W + max(c.width for _, c in group) + 10
        sh = sum(c.height + GAP for _, c in group)
        sheet = Image.new("RGB", (sw, sh), "white")
        d = ImageDraw.Draw(sheet)
        y = 0
        for i, c in group:
            d.line([(0, y), (sw, y)], fill=(170, 170, 170), width=2)
            d.text((8, y + GAP // 2 + max(0, c.height // 2 - 14)), f"[{i}]", fill=(220, 0, 0), font=font)
            sheet.paste(c, (LABEL_W, y + GAP // 2))
            y += c.height + GAP
        sheets.append(([i for i, _ in group], sheet))
    return sheets


def _parse(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError(f"resposta sem JSON: {raw[:200]}")
    data = json.loads(m.group(0))
    textos = data.get("textos", data)
    if isinstance(textos, list):
        textos = {str(i + 1): t for i, t in enumerate(textos)}
    return {str(k).strip("[] "): v for k, v in textos.items()}


class _VisionReader:
    name = "?"

    def _ask(self, png_b64: str, prompt: str) -> str:  # implementado nas subclasses
        raise NotImplementedError

    def read(self, img: np.ndarray, bubbles) -> list[str | None]:
        """Devolve a leitura de cada balão (None = mantém o que o EasyOCR leu)."""
        out: list[str | None] = [None] * len(bubbles)
        for ids, sheet in build_sheets(img, bubbles):
            hints = json.dumps({str(i): bubbles[i - 1].text for i in ids}, ensure_ascii=False)
            buf = io.BytesIO()
            sheet.save(buf, format="PNG")
            try:
                data = _parse(self._ask(base64.b64encode(buf.getvalue()).decode(), PROMPT.format(hints=hints)))
            except Exception as e:  # noqa: BLE001
                log.warning("leitura com %s falhou (%s); mantendo o EasyOCR", self.name, e)
                continue
            for i in ids:
                t = data.get(str(i))
                if not isinstance(t, str) or not t.strip():
                    continue
                t = re.sub(r"\s+", " ", t).strip()
                ocr = bubbles[i - 1].text
                if len(t) > 3 * len(ocr) + 25:  # muito maior que o OCR: provável alucinação
                    log.warning("leitura descartada (longa demais): %r", t[:80])
                    continue
                out[i - 1] = t
        return out


    def read_translate(self, img: np.ndarray, bubbles, context: dict | None = None):
        """Lê E traduz numa chamada só. Devolve [(en, pt), ...]; None onde não veio
        (o pipeline traduz depois só o que faltar)."""
        out: list[tuple[str | None, str | None]] = [(None, None)] * len(bubbles)
        extras = _extras(context)
        for ids, sheet in build_sheets(img, bubbles):
            hints = json.dumps({str(i): bubbles[i - 1].text for i in ids}, ensure_ascii=False)
            buf = io.BytesIO()
            sheet.save(buf, format="PNG")
            prompt = PROMPT_COMBINED.format(extras=extras, hints=hints)
            try:
                raw = self._ask(base64.b64encode(buf.getvalue()).decode(), prompt)
                m = re.search(r"\{.*\}", raw, re.S)
                if not m:
                    raise ValueError(f"resposta sem JSON: {raw[:200]}")
                data = json.loads(m.group(0))
                items = data.get("baloes", data)
                if isinstance(items, list):
                    items = {str(i + 1): v for i, v in enumerate(items)}
                items = {str(k).strip("[] "): v for k, v in items.items()}
            except Exception as e:  # noqa: BLE001
                log.warning("leitura+tradução com %s falhou (%s); usando OCR + tradutor", self.name, e)
                continue
            for i in ids:
                item = items.get(str(i))
                if not isinstance(item, dict):
                    continue
                en = re.sub(r"\s+", " ", str(item.get("en") or "")).strip() or None
                pt = re.sub(r"\s+", " ", str(item.get("pt") or "")).strip() or None
                if en and len(en) > 3 * len(bubbles[i - 1].text) + 25:
                    log.warning("leitura descartada (longa demais): %r", en[:80])
                    en, pt = None, None
                from pipeline import untranslated

                if en and pt and untranslated(pt, en):
                    pt = None  # devolveu o inglês no lugar da tradução: o tradutor refaz
                out[i - 1] = (en, pt)
        return out


class OllamaReader(_VisionReader):
    name = "ollama"

    def __init__(self):
        self.model = os.getenv("VISION_MODEL", "qwen2.5vl:7b")
        self.url = os.getenv("OLLAMA_URL", "http://localhost:11434")
        self.name = f"ollama ({self.model})"

    def _ask(self, png_b64: str, prompt: str) -> str:
        import requests

        r = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "user", "content": prompt, "images": [png_b64]}],
            },
            timeout=600,
        )
        r.raise_for_status()
        return r.json()["message"]["content"]


class ClaudeReader(_VisionReader):
    name = "claude"

    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")

    def _ask(self, png_b64: str, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=4096,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


def get_text_reader():
    choice = os.getenv("READER", "ocr").lower()
    try:
        if choice == "ollama":
            return OllamaReader()
        if choice == "claude":
            return ClaudeReader()
    except Exception as e:  # noqa: BLE001
        log.warning("leitor %s não carregou (%s); usando só o EasyOCR", choice, e)
    return None
