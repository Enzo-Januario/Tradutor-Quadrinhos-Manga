"""Servidor local: recebe a imagem da página e devolve a página traduzida (PNG).

Rodar:  uvicorn main:app --port 8000
"""
import hashlib
import logging
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from pipeline import get_reader, translate_page
from translators import get_translator

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tradutor")

translator = get_translator()
_cache: "OrderedDict[str, bytes]" = OrderedDict()
CACHE_MAX = 300
_work_lock = threading.Lock()  # OCR/GPU: uma página por vez


@asynccontextmanager
async def lifespan(_app):
    log.info("Carregando OCR (na primeira vez baixa os modelos)...")
    get_reader()
    log.info("Pronto. Tradutor: %s", translator.name)
    yield


app = FastAPI(title="Manga Tradutor", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"ok": True, "translator": translator.name, "cache": len(_cache)}


@app.post("/translate")
def translate(file: UploadFile = File(...)):
    data = file.file.read()
    if not data:
        raise HTTPException(400, "imagem vazia")
    key = hashlib.sha1(data).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return Response(_cache[key], media_type="image/png", headers={"X-Cache": "hit"})

    t0 = time.time()
    try:
        with _work_lock:
            out, bubbles = translate_page(data, translator)
    except Exception as e:  # noqa: BLE001
        log.exception("falha ao traduzir")
        raise HTTPException(500, f"falha ao traduzir: {e}") from e

    log.info("página traduzida: %d balões em %.1fs", len(bubbles), time.time() - t0)
    for b in bubbles:
        log.debug("  %r -> %r", b.text, b.translation)
    _cache[key] = out
    if len(_cache) > CACHE_MAX:
        _cache.popitem(last=False)
    return Response(out, media_type="image/png", headers={"X-Cache": "miss"})
