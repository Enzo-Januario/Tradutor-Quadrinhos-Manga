"""Servidor local: recebe a imagem da página e devolve a página traduzida (PNG).

Rodar:  uvicorn main:app --port 8000
"""
import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from detector import get_detector
from pipeline import get_reader, is_combined, ocr_scale, translate_page
from reader import get_text_reader
from translators import get_translator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tradutor")

translator = get_translator()
GLOSSARY_FILE = Path(__file__).with_name("glossario.json")
CONTEXT_LINES = 25  # quantas falas anteriores do capítulo o LLM recebe

_cache: "OrderedDict[str, tuple[bytes, list[tuple[str, str]]]]" = OrderedDict()
CACHE_MAX = 300
_contexts: "OrderedDict[str, deque]" = OrderedDict()  # capítulo -> últimas falas (en, pt)
_work_lock = threading.Lock()  # OCR/GPU: uma página por vez


def chapter_key(url: str) -> str:
    """Mesmo capítulo = mesma URL sem ?query/#hash e sem o número de página no final."""
    if not url:
        return ""
    parts = urlsplit(url)
    path = re.sub(r"/(page[-_]?)?\d+/?$", "", parts.path.rstrip("/"))
    return f"{parts.netloc}{path}"


def load_glossary(url: str) -> tuple[dict[str, str], list[str]]:
    """Lê glossario.json a cada página (dá pra editar sem reiniciar o servidor).
    A seção "*" vale pra tudo; outras seções valem quando o nome aparece na URL.
    Dentro de uma seção, "_notas" é um texto livre sobre os personagens."""
    try:
        data = json.loads(GLOSSARY_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}, []
    except Exception as e:  # noqa: BLE001
        log.warning("glossario.json inválido: %s", e)
        return {}, []
    terms: dict[str, str] = {}
    notes: list[str] = []
    for key, section in data.items():
        if key.startswith("_") or not isinstance(section, dict):
            continue
        if key == "*" or key.lower() in url.lower():
            for k, v in section.items():
                if k == "_notas":
                    notes.extend(v if isinstance(v, list) else [str(v)])
                elif not k.startswith("_"):
                    terms[k] = v
    return terms, notes


def remember(chapter: str, pairs: list[tuple[str, str]]) -> None:
    if not chapter or not pairs:
        return
    ctx = _contexts.setdefault(chapter, deque(maxlen=CONTEXT_LINES))
    _contexts.move_to_end(chapter)
    ctx.extend(pairs)
    while len(_contexts) > 50:
        _contexts.popitem(last=False)


@asynccontextmanager
async def lifespan(_app):
    log.info("Carregando OCR (na primeira vez baixa os modelos)...")
    get_reader()
    det = get_detector()
    rd = get_text_reader()
    log.info(
        "Pronto. Tradutor: %s | Detector: %s | Leitura: %s%s | OCR em %d%%",
        translator.name, det.name if det else "branco do balão", rd.name if rd else "EasyOCR",
        " (lê e traduz numa chamada só)" if is_combined(rd, translator) else "",
        round(ocr_scale(rd) * 100),
    )
    yield


app = FastAPI(title="Manga Tradutor", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    det = get_detector()
    return {"ok": True, "translator": translator.name, "detector": det.name if det else "off", "cache": len(_cache)}


@app.post("/translate")
def translate(file: UploadFile = File(...), page: str = Form(""), title: str = Form("")):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "imagem vazia")
    chapter = chapter_key(page)
    key = hashlib.sha1(data).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        out, pairs = _cache[key]
        remember(chapter, pairs)
        return Response(out, media_type="image/png", headers={"X-Cache": "hit"})

    try:
        with _work_lock:
            t0 = time.time()  # mede só o processamento, não a espera na fila
            terms, notes = load_glossary(f"{page} {title}")  # seção pode estar na URL ou no título da aba
            context = {"glossary": terms, "notes": notes, "previous": list(_contexts.get(chapter, []))}
            out, bubbles = translate_page(data, translator, context=context)
            pairs = [(b.text, b.translation) for b in bubbles if b.translation]
            remember(chapter, pairs)
    except Exception as e:  # noqa: BLE001
        log.exception("falha ao traduzir")
        raise HTTPException(500, f"falha ao traduzir: {e}") from e

    log.info(
        "página traduzida: %d balões em %.1fs (contexto: %d falas, glossário: %d termos)",
        len(bubbles), time.time() - t0, len(context["previous"]), len(context["glossary"]),
    )
    for b in bubbles:
        log.debug("  %r -> %r", b.text, b.translation)
    _cache[key] = (out, pairs)
    if len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return Response(out, media_type="image/png", headers={"X-Cache": "miss"})
