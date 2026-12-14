"""Pipeline de tradução de uma página de mangá.

detectar texto (OCR) -> agrupar linhas em balões -> traduzir -> apagar texto original -> desenhar tradução
"""
from __future__ import annotations

import glob
import io
import os
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- OCR

_reader = None
_reader_lock = threading.Lock()


def get_reader():
    """Carrega o EasyOCR uma única vez (o primeiro uso baixa ~100 MB de modelos)."""
    global _reader
    with _reader_lock:
        if _reader is None:
            import easyocr
            import torch

            _reader = easyocr.Reader(["en"], gpu=torch.cuda.is_available())
    return _reader


@dataclass
class Line:
    x0: int
    y0: int
    x1: int
    y1: int
    text: str

    @property
    def h(self) -> int:
        return max(1, self.y1 - self.y0)

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


@dataclass
class Bubble:
    lines: list[Line]
    text: str = ""
    was_upper: bool = False
    translation: str = ""
    bg: tuple[int, int, int] = (255, 255, 255)
    meta: dict = field(default_factory=dict)

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (
            min(l.x0 for l in self.lines),
            min(l.y0 for l in self.lines),
            max(l.x1 for l in self.lines),
            max(l.y1 for l in self.lines),
        )

    @property
    def line_h(self) -> float:
        return float(np.median([l.h for l in self.lines]))


def detect_lines(img: np.ndarray, min_conf: float = 0.2, scale: float = 1.0) -> list[Line]:
    """scale < 1 procura o texto numa versão menor da imagem (bem mais rápido); a leitura
    das letras continua na imagem original."""
    results = get_reader().readtext(img, paragraph=False, mag_ratio=scale)
    lines = []
    for pts, text, conf in results:
        text = text.strip()
        if conf < min_conf or not re.search(r"[A-Za-z]", text):
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        lines.append(Line(int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)), text))
    return lines


# ---------------------------------------------------------------- agrupamento


def _same_bubble(a: Line, b: Line) -> bool:
    if max(a.h, b.h) > 1.8 * min(a.h, b.h):  # tamanhos de fonte muito diferentes
        return False
    h = (a.h + b.h) / 2
    vgap = max(b.y0 - a.y1, a.y0 - b.y1)  # negativo = mesma faixa vertical
    hoverlap = min(a.x1, b.x1) - max(a.x0, b.x0)  # negativo = distância horizontal
    if vgap < 0:  # lado a lado na mesma linha
        return -hoverlap < 1.0 * h
    return vgap < 0.75 * h and hoverlap > -0.5 * h


def group_lines(lines: list[Line]) -> list[Bubble]:
    parent = list(range(len(lines)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            if _same_bubble(lines[i], lines[j]):
                parent[find(i)] = find(j)

    groups: dict[int, list[Line]] = {}
    for i, ln in enumerate(lines):
        groups.setdefault(find(i), []).append(ln)

    bubbles = []
    for members in groups.values():
        # ordena em leitura: linhas de cima pra baixo, e dentro da linha da esquerda pra direita
        members.sort(key=lambda l: l.y0)
        rows: list[list[Line]] = []
        for ln in members:
            if rows and abs(ln.cy - np.mean([r.cy for r in rows[-1]])) < 0.5 * ln.h:
                rows[-1].append(ln)
            else:
                rows.append([ln])
        bubbles.append(make_bubble([ln for row in rows for ln in sorted(row, key=lambda l: l.x0)]))
    return bubbles


def make_bubble(ordered: list[Line]) -> Bubble:
    b = Bubble(lines=ordered)
    b.text, b.was_upper = normalize_text(join_lines([l.text for l in ordered]))
    return b


def reading_order(bubbles: list[Bubble]) -> list[Bubble]:
    # mangá: de cima pra baixo, da direita pra esquerda (aproximado)
    return sorted(bubbles, key=lambda b: (b.box[1] // 200, -b.box[0]))


# ---------------------------------------------------------------- balões


def attach_balloons(img: np.ndarray, bubbles: list[Bubble]) -> tuple[list[Bubble], np.ndarray]:
    """Acha o balão de cada grupo de texto: a região clara e fechada que o envolve.
    Grupos dentro do mesmo balão viram um só (mangá costuma ter 2 blocos num balão)."""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    white = (gray > 200).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=4)

    by_label: dict[int, list[Bubble]] = {}
    loose: list[Bubble] = []
    for b in bubbles:
        x0, y0, x1, y1 = b.box
        pad = max(3, int(b.line_h * 0.5))
        win = labels[max(0, y0 - pad):min(H, y1 + pad), max(0, x0 - pad):min(W, x1 + pad)]
        vals = win[win > 0]
        if vals.size == 0:
            loose.append(b)
            continue
        lab = int(np.bincount(vals).argmax())
        lx, ly, lw, lh, area = stats[lab]
        contains = lx <= x0 + 2 and ly <= y0 + 2 and lx + lw >= x1 - 2 and ly + lh >= y1 - 2
        touches_edge = lx == 0 or ly == 0 or lx + lw == W or ly + lh == H
        if area > 0.30 * H * W or not contains or touches_edge:
            loose.append(b)  # fundo da página / painel aberto: não é um balão
            continue
        by_label.setdefault(lab, []).append(b)

    out = drop_sfx(loose, [g for gs in by_label.values() for g in gs])
    for lab, group in by_label.items():
        group.sort(key=lambda g: (g.box[1], -g.box[0]))  # bloco de cima primeiro
        merged = make_bubble([ln for g in group for ln in g.lines])
        merged.meta = {"label": lab, "rect": tuple(int(v) for v in stats[lab][:4])}
        out.append(merged)
    return reading_order(out), labels


def is_sfx(g: Bubble, ref_h: float | None) -> bool:
    """Onomatopeia/efeito sonoro fora de balão: letras grandes demais ou poucas letras repetidas
    (HUOOO, BAM, DOOOM). Essas ficam como estão, sem apagar nem traduzir."""
    letters = [c.lower() for c in g.text if c.isalpha()]
    if not letters:
        return True
    if len(letters) <= 10 and len(set(letters)) <= 3:
        return True
    return bool(ref_h) and g.line_h > 1.6 * ref_h


def drop_sfx(loose: list[Bubble], ref: list[Bubble]) -> list[Bubble]:
    base = ref or loose
    ref_h = float(np.median([g.line_h for g in base])) if base else None
    return [g for g in loose if not is_sfx(g, ref_h)]


def attach_detected(groups: list[Bubble], dets) -> list[Bubble] | None:
    """Usa as detecções da rede neural: cada grupo de texto vai pro balão detectado que o contém;
    grupos fora de qualquer balão/texto detectado são descartados (ruído do OCR no desenho)."""
    if not dets:
        return None
    balloons = sorted(
        (d for d in dets if d.kind == "bubble"),
        key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]),  # menor primeiro
    )
    texts = [d for d in dets if d.kind != "bubble"]

    def inside(d, x, y, m=0.0):
        x0, y0, x1, y1 = d.box
        return x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m

    by_det: dict[int, list[Bubble]] = {}
    out: list[Bubble] = []
    for g in groups:
        x0, y0, x1, y1 = g.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        owner = None
        for i, d in enumerate(balloons):
            if inside(d, cx, cy) and (
                d.mask is None
                or d.mask[min(int(cy), d.mask.shape[0] - 1), min(int(cx), d.mask.shape[1] - 1)]
            ):
                owner = i
                break
        if owner is not None:
            by_det.setdefault(owner, []).append(g)
        elif not texts or any(inside(d, cx, cy, g.line_h) for d in texts):
            # texto fora de balão (narração, placa...). Se o modelo só detecta balões
            # (sem classe de texto), não dá pra filtrar ruído: mantém tudo.
            out.append(g)
    out = drop_sfx(out, [g for gs in by_det.values() for g in gs])
    for i, gs in by_det.items():
        gs.sort(key=lambda g: (g.box[1], -g.box[0]))
        merged = make_bubble([ln for g in gs for ln in g.lines])
        x0, y0, x1, y1 = balloons[i].box
        merged.meta = {"rect": (x0, y0, x1 - x0, y1 - y0), "mask": balloons[i].mask}
        out.append(merged)
    return reading_order(out)


def join_lines(parts: list[str]) -> str:
    out = ""
    for t in parts:
        t = re.sub(r"(?<!\w)\|(?!\w)", "I", t)  # OCR costuma ler "I" como "|"
        if out.endswith("-") and len(out) > 1 and out[-2].isalpha():
            out = out[:-1] + t  # palavra quebrada com hífen
        elif out:
            out += " " + t
        else:
            out = t
    out = re.sub(r"_+(?=\s|$)", "...", out)  # OCR lê "..." como "_"
    return re.sub(r"\s+", " ", out).strip()


def normalize_text(text: str) -> tuple[str, bool]:
    """Mangá em inglês costuma ser TODO EM MAIÚSCULAS; tradutores vão melhor com caixa normal."""
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        t = text.lower()
        t = re.sub(r"(^|[.!?…]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
        t = re.sub(r"\bi\b", "I", t)
        return t, True
    return text, False


# ---------------------------------------------------------------- limpeza


def _balloon_interior(img: np.ndarray, b: Bubble, labels: np.ndarray | None):
    """Máscara do interior do balão, recortada no retângulo dele."""
    lx, ly, lw, lh = b.meta["rect"]
    gray = cv2.cvtColor(img[ly:ly + lh, lx:lx + lw], cv2.COLOR_RGB2GRAY)
    mask = b.meta.get("mask")
    if mask is not None:
        # máscara do modelo de segmentação: encolhe um pouco pra não apagar o contorno do balão
        k = max(3, int(b.line_h * 0.25)) | 1
        return cv2.erode(mask[ly:ly + lh, lx:lx + lw], np.ones((k, k), np.uint8))
    if "label" in b.meta and labels is not None:
        comp = (labels[ly:ly + lh, lx:lx + lw] == b.meta["label"]).astype(np.uint8) * 255
    else:
        # só temos a caixa do detector: o balão é a maior região branca dentro dela.
        # (funciona mesmo com balão cortado pela borda do painel, porque recortamos na caixa)
        n, lab, st, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8), connectivity=4)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] < 0.35 * lw * lh:
            return None  # balão escuro/colorido ou caixa errada: deixa a limpeza por linha cuidar
        comp = (lab == i).astype(np.uint8) * 255
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def clean_balloon(img: np.ndarray, b: Bubble, labels: np.ndarray | None = None) -> bool:
    """Apaga TODO o texto dentro do balão (até o que o OCR não detectou e rastros cinza-claro
    de texto antigo): tudo que é mais escuro que o fundo, está dentro do balão e tem tamanho
    de letra. Devolve False se não deu."""
    interior = _balloon_interior(img, b, labels)
    if interior is None or not (interior > 0).any():
        return False
    lx, ly, lw, lh = b.meta["rect"]
    region = img[ly:ly + lh, lx:lx + lw]
    gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
    bg_level = float(np.percentile(gray[interior > 0], 90))
    if bg_level <= 200:
        return False  # balão escuro/hachurado: deixa a limpeza por linha cuidar
    # "branco" = perto da cor do fundo. Rastros cinza-claro (ex.: 215 num balão 255) viram texto.
    white = ((gray > max(200.0, bg_level - 25)) & (interior > 0)).astype(np.uint8) * 255
    holes = cv2.bitwise_and(interior, cv2.bitwise_not(white))
    n, hl, hs, _ = cv2.connectedComponentsWithStats(holes, connectivity=8)
    erase = np.zeros_like(interior)
    for i in range(1, n):
        if hs[i, 3] <= 2.5 * b.line_h and hs[i, 2] <= 0.95 * lw:  # tamanho de letra, não arte
            erase[hl == i] = 255
    erase = cv2.bitwise_and(cv2.dilate(erase, np.ones((3, 3), np.uint8)), interior)
    color = np.median(region[white > 0], axis=0).astype(np.uint8)
    region[erase > 0] = color
    b.bg = tuple(int(c) for c in color)
    return True


def clean_text(img: np.ndarray, bubbles: list[Bubble], labels: np.ndarray | None = None) -> np.ndarray:
    """Apaga o texto original. Fundo liso (balão branco) -> preenche; fundo com arte -> inpainting."""
    img = img.copy()
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    done = {id(b) for b in bubbles if "rect" in b.meta and clean_balloon(img, b, labels)}

    def ring_of(x0, y0, x1, y1):
        return np.concatenate(
            [img[y0, x0:x1], img[y1 - 1, x0:x1], img[y0:y1, x0], img[y0:y1, x1 - 1]]
        ).astype(np.float32)

    for b in bubbles:
        if id(b) in done:
            continue
        # 1) balão inteiro: se a borda em volta do bloco de texto é lisa, apaga tudo
        #    (pega também letras soltas que o OCR não detectou, tipo um "I" isolado)
        pad = max(3, int(b.line_h * 0.3))
        bx0, by0, bx1, by1 = b.box
        x0, y0, x1, y1 = max(0, bx0 - pad), max(0, by0 - pad), min(W, bx1 + pad), min(H, by1 + pad)
        ring = ring_of(x0, y0, x1, y1)
        if ring.std(axis=0).mean() < 12:
            color = np.median(ring, axis=0)
            img[y0:y1, x0:x1] = color.astype(np.uint8)
            b.bg = tuple(int(c) for c in color)
            continue

        # 2) senão, linha por linha: fundo liso -> preenche; arte por trás -> inpainting
        bgs = []
        for ln in b.lines:
            pad = max(2, int(ln.h * 0.15))
            x0, y0 = max(0, ln.x0 - pad), max(0, ln.y0 - pad)
            x1, y1 = min(W, ln.x1 + pad), min(H, ln.y1 + pad)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            ring = ring_of(x0, y0, x1, y1)
            color = np.median(ring, axis=0)
            bgs.append(color)
            if ring.std(axis=0).mean() < 20:
                img[y0:y1, x0:x1] = color.astype(np.uint8)
            else:
                mask[y0:y1, x0:x1] = 255
        if bgs:
            b.bg = tuple(int(c) for c in np.median(bgs, axis=0))
    if mask.any():
        img = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA)
    return img


# ---------------------------------------------------------------- desenho

_FONT_CANDIDATES = [
    os.getenv("FONT_PATH", ""),
    *sorted(glob.glob(os.path.join(os.path.dirname(__file__), "fonts", "*.[ot]tf"))),
    "C:/Windows/Fonts/comicbd.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


@lru_cache(maxsize=1)
def _font_path() -> str | None:
    return next((p for p in _FONT_CANDIDATES if p and os.path.isfile(p)), None)


@lru_cache(maxsize=128)
def load_font(size: int) -> ImageFont.FreeTypeFont:
    path = _font_path()
    return ImageFont.truetype(path, size) if path else ImageFont.load_default(size=size)


def wrap(text: str, font, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        test = f"{cur} {word}".strip()
        if not cur or font.getlength(test) <= max_w:
            cur = test
        else:
            lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def fit_text(text: str, box_w: int, box_h: int, start: int, min_size: int = 9):
    for size in range(max(start, min_size), min_size - 1, -1):
        font = load_font(size)
        lines = wrap(text, font, box_w)
        lh = size * 1.12
        if lh * len(lines) <= box_h and all(font.getlength(l) <= box_w for l in lines):
            return font, lines, lh
    font = load_font(min_size)
    return font, wrap(text, font, box_w), min_size * 1.12


def render(img: Image.Image, bubbles: list[Bubble]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    W, H = img.size
    for b in bubbles:
        text = b.translation.strip()
        if not text:
            continue
        if b.was_upper:
            text = text.upper()
        x0, y0, x1, y1 = b.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        # português costuma ser ~20-30% mais longo: dá um pouco de folga à caixa
        bw = min(W, int((x1 - x0) * 1.2) + 6)
        bh = min(H, int((y1 - y0) * 1.3) + 6)
        if "rect" in b.meta:
            # temos o balão: centraliza nele e usa o retângulo que cabe dentro da elipse
            lx, ly, lw, lh = b.meta["rect"]
            cx, cy = lx + lw / 2, ly + lh / 2
            bw, bh = max(bw, int(lw * 0.72)), max(bh, int(lh * 0.72))
            bw, bh = min(bw, int(lw * 0.85)), min(bh, int(lh * 0.85))
        font, lines, lh = fit_text(text, bw, bh, start=int(b.line_h * 0.95))
        lum = 0.299 * b.bg[0] + 0.587 * b.bg[1] + 0.114 * b.bg[2]
        fill = (0, 0, 0) if lum > 128 else (255, 255, 255)
        stroke = max(1, font.size // 12)
        top = cy - lh * len(lines) / 2
        for i, line in enumerate(lines):
            tw = font.getlength(line)
            x = min(max(2, cx - tw / 2), W - tw - 2)
            draw.text(
                (x, top + i * lh), line, font=font, fill=fill,
                stroke_width=stroke, stroke_fill=b.bg,
            )
    return img


# ---------------------------------------------------------------- tudo junto


def ocr_scale(reader) -> float:
    """Com leitura por visão, o EasyOCR só precisa ACHAR o texto: dá pra procurar numa imagem
    menor (60%). Sem ela, ele também lê, então usa o tamanho original. OCR_SCALE muda isso."""
    env = os.getenv("OCR_SCALE")
    if env:
        return float(env)
    return 0.6 if reader else 1.0


def _model_of(obj) -> str | None:
    return getattr(getattr(obj, "primary", obj), "model", None)


def is_combined(reader, translator) -> bool:
    """Leitura e tradução numa chamada só quando os dois usam o MESMO modelo (COMBINED=0 desliga)."""
    if not reader or os.getenv("COMBINED", "auto") == "0" or not hasattr(reader, "read_translate"):
        return False
    return _model_of(reader) is not None and _model_of(reader) == _model_of(translator)


def translate_page(
    data: bytes, translator, ocr=detect_lines, context: dict | None = None, detector="auto", reader="auto"
) -> tuple[bytes, list[Bubble]]:
    import logging
    import time

    times: dict[str, float] = {}
    clock = [time.time()]

    def lap(name: str) -> None:
        now = time.time()
        times[name] = now - clock[0]
        clock[0] = now

    pil = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.array(pil)
    if detector == "auto":
        from detector import get_detector

        detector = get_detector()
    if reader == "auto":
        from reader import get_text_reader

        reader = get_text_reader()

    if ocr is detect_lines:
        lines = detect_lines(arr, scale=ocr_scale(reader))
    else:
        lines = ocr(arr)
    groups = group_lines(lines)
    lap("ocr")
    labels = None
    bubbles = attach_detected(groups, detector.detect(arr)) if (detector and groups) else None
    lap("detector")
    if bubbles is None:  # sem detector (ou ele não achou nada): detecção pelo branco do balão
        bubbles, labels = attach_balloons(arr, groups)

    if reader and bubbles:
        # relê cada balão com o modelo de visão (antes de apagar o texto original!)
        if is_combined(reader, translator):
            results = reader.read_translate(arr, bubbles, context)  # lê e traduz numa chamada só
        else:
            results = [(t, None) for t in reader.read(arr, bubbles)]
        for b, (en, pt) in zip(bubbles, results):
            if en:
                b.text, upper = normalize_text(en)
                b.was_upper = b.was_upper or upper  # o OCR vê bem se era tudo maiúsculo
            if pt:
                b.translation = pt
        lap("leitura+traducao" if is_combined(reader, translator) else "leitura")

    if bubbles:
        todo = [b for b in bubbles if not b.translation]  # o que ainda falta traduzir
        if todo:
            for b, t in zip(todo, translator.translate([b.text for b in todo], context)):
                b.translation = t
            lap("traducao")
        arr = clean_text(arr, bubbles, labels)
        pil = render(Image.fromarray(arr), bubbles)
    out = io.BytesIO()
    pil.save(out, format="PNG")
    lap("desenho")
    logging.getLogger("tradutor").info(
        "  tempos: %s", " | ".join(f"{k} {v:.1f}s" for k, v in times.items())
    )
    return out.getvalue(), bubbles
