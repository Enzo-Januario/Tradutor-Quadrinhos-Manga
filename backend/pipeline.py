"""Pipeline de tradução de uma página de mangá.

detectar texto (OCR) -> agrupar linhas em balões -> traduzir -> apagar texto original -> desenhar tradução
"""
from __future__ import annotations

import glob
import logging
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


def _order_lines(lines: list[Line]) -> list[Line]:
    """Ordem de leitura dentro de um bloco: linhas de cima pra baixo, esquerda pra direita."""
    rows: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l: l.y0):
        if rows and abs(ln.cy - np.mean([r.cy for r in rows[-1]])) < 0.5 * ln.h:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [ln for row in rows for ln in sorted(row, key=lambda l: l.x0)]


def _gaps(intervals: list[tuple[float, float]], min_gap: float) -> list[float]:
    """Pontos de corte onde há um vão >= min_gap sem nenhum intervalo cobrindo."""
    cuts, end = [], None
    for a, b in sorted(intervals):
        if end is not None and a - end >= min_gap:
            cuts.append((a + end) / 2)
        end = b if end is None else max(end, b)
    return cuts


def split_blocks(lines: list[Line]) -> list[list[Line]]:
    """Separa o texto de UM balão em blocos só onde há um corredor vazio de verdade:
    uma faixa vertical sem nenhum texto de cima a baixo (colunas) ou uma faixa horizontal
    vazia bem maior que o espaço entre linhas. Linha quebrada em pedaços pelo OCR não cria
    corredor (as outras linhas do bloco atravessam o vão), então não vira bloco à parte."""
    if len(lines) <= 1:
        return [lines]
    h = float(np.median([l.h for l in lines]))
    for axis, min_gap in (("x", 0.6 * h), ("y", 0.9 * h)):
        if axis == "x":
            cuts = _gaps([(l.x0, l.x1) for l in lines], min_gap)
            key = lambda l: (l.x0 + l.x1) / 2  # noqa: E731
        else:
            cuts = _gaps([(l.y0, l.y1) for l in lines], min_gap)
            key = lambda l: l.cy  # noqa: E731
        if cuts:
            parts: list[list[Line]] = [[] for _ in range(len(cuts) + 1)]
            for l in lines:
                parts[sum(key(l) > c for c in cuts)].append(l)
            return [blk for part in parts if part for blk in split_blocks(part)]
    return [lines]


def make_bubble(ordered: list[Line]) -> Bubble:
    b = Bubble(lines=ordered)
    b.text, b.was_upper = normalize_text(join_lines([l.text for l in ordered]))
    return b


def reading_order(bubbles: list[Bubble]) -> list[Bubble]:
    """Mangá: de cima pra baixo, da direita pra esquerda (aproximado). Blocos do mesmo balão
    ficam juntos e na ordem deles."""
    def key(b: Bubble):
        if b.meta.get("block"):
            x, y, _, _ = b.meta["rect"]
            return (y // 200, -x, b.meta["block_index"])
        return (b.box[1] // 200, -b.box[0], 0)

    return sorted(bubbles, key=key)


def block_limits(g: Bubble, blocks: list[Bubble], balloon_box) -> tuple[float, float, float, float]:
    """Área que um bloco pode ocupar sem invadir os outros blocos do mesmo balão."""
    xmin, ymin, xmax, ymax = (float(v) for v in balloon_box)
    ax0, ay0, ax1, ay1 = g.box
    gap = g.line_h * 0.4
    for o in blocks:
        if o is g:
            continue
        bx0, by0, bx1, by1 = o.box
        if min(ax1, bx1) - max(ax0, bx0) > 0:  # um em cima do outro
            if by1 <= ay0:
                ymin = max(ymin, (by1 + ay0) / 2 + gap / 2) if by1 + gap < ay0 else max(ymin, by1 + gap)
            elif by0 >= ay1:
                ymax = min(ymax, (ay1 + by0) / 2 - gap / 2) if ay1 + gap < by0 else min(ymax, by0 - gap)
        if min(ay1, by1) - max(ay0, by0) > 0:  # lado a lado
            if bx1 <= ax0:
                xmin = max(xmin, (bx1 + ax0) / 2)
            elif bx0 >= ax1:
                xmax = min(xmax, (ax1 + bx0) / 2)
    return xmin, ymin, xmax, ymax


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

    out = drop_sfx(merge_stacked(loose), [g for gs in by_label.values() for g in gs])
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
    if any(w in _EN_WORDS for w in re.findall(r"[a-z']+", g.text.lower())):
        return False  # palavra comum do inglês ("WHY...", "NO!") é fala, não onomatopeia
    if len(letters) <= 10 and len(set(letters)) <= 3 and len(letters) >= len(set(letters)) + 2:
        return True  # poucas letras e repetidas: HUOOO, DOOOM, AAAH
    return bool(ref_h) and g.line_h > 1.6 * ref_h


def merge_stacked(groups: list[Bubble]) -> list[Bubble]:
    """Junta blocos de texto solto que estão um embaixo do outro, alinhados e com no máximo
    ~1 linha de vão (o OCR às vezes perde uma linha no meio de uma frase)."""
    groups = list(groups)
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a, b = groups[i], groups[j]
                if max(a.line_h, b.line_h) > 1.5 * min(a.line_h, b.line_h):
                    continue
                ax0, ay0, ax1, ay1 = a.box
                bx0, by0, bx1, by1 = b.box
                overlap = min(ax1, bx1) - max(ax0, bx0)
                narrow = min(ax1 - ax0, bx1 - bx0)
                vgap = max(by0 - ay1, ay0 - by1)
                h = (a.line_h + b.line_h) / 2
                wide = max(ax1 - ax0, bx1 - bx0)
                centered = abs((ax0 + ax1) / 2 - (bx0 + bx1) / 2) < 0.25 * wide
                # empilhados com até ~1 linha de vão, ou bem centralizados com até ~3 linhas
                # de vão (o OCR às vezes perde linhas no meio de um bloco de narração)
                if (overlap > 0.3 * narrow and -h < vgap < 1.8 * h) or (centered and -h < vgap < 3.4 * h):
                    groups[i] = make_bubble(_order_lines(a.lines + b.lines))
                    del groups[j]
                    changed = True
                    break
            if changed:
                break
    return groups


def drop_sfx(loose: list[Bubble], ref: list[Bubble]) -> list[Bubble]:
    base = ref or loose
    ref_h = float(np.median([g.line_h for g in base])) if base else None
    return [g for g in loose if not is_sfx(g, ref_h)]


def attach_detected(lines: list[Line], dets) -> list[Bubble] | None:
    """Usa as detecções da rede neural. Cada LINHA do OCR vai pro balão que a contém e só
    depois as linhas são agrupadas dentro de cada balão. (Agrupar antes juntava falas de
    balões vizinhos que estão na mesma altura.) Linhas fora de qualquer balão/texto detectado
    são descartadas (ruído do OCR no desenho)."""
    if not dets:
        return None
    balloons = [d for d in dets if d.kind == "bubble"]
    texts = [d for d in dets if d.kind != "bubble"]

    def inside(d, x, y, m=0.0):
        x0, y0, x1, y1 = d.box
        return x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m

    def in_mask(d, x, y):
        if d.mask is None:
            return True
        return bool(d.mask[min(int(y), d.mask.shape[0] - 1), min(int(x), d.mask.shape[1] - 1)])

    def closeness(d, x, y):  # 0 = centro do balão; balões vizinhos se sobrepõem nas caixas
        x0, y0, x1, y1 = d.box
        return ((x - (x0 + x1) / 2) / max(1, x1 - x0)) ** 2 + ((y - (y0 + y1) / 2) / max(1, y1 - y0)) ** 2

    by_det: dict[int, list[Line]] = {}
    free: list[Line] = []
    for ln in lines:
        cx, cy = (ln.x0 + ln.x1) / 2, ln.cy
        cands = [i for i, d in enumerate(balloons) if inside(d, cx, cy) and in_mask(d, cx, cy)]
        if cands:
            owner = min(cands, key=lambda i: closeness(balloons[i], cx, cy))
            by_det.setdefault(owner, []).append(ln)
        else:
            free.append(ln)

    inside_groups: list[Bubble] = []
    out: list[Bubble] = []
    for i, lns in by_det.items():
        gs = [make_bubble(_order_lines(blk)) for blk in split_blocks(lns)]  # blocos deste balão
        inside_groups += gs
        gs.sort(key=lambda g: (g.box[1], -g.box[0]))  # bloco de cima primeiro
        x0, y0, x1, y1 = balloons[i].box
        base = {"rect": (x0, y0, x1 - x0, y1 - y0), "mask": balloons[i].mask}
        if len(gs) == 1 or os.getenv("BLOCKS", "1") == "0":
            merged = make_bubble([ln for g in gs for ln in g.lines])
            merged.meta = dict(base)
            out.append(merged)
        else:
            # vários blocos no mesmo balão (ex.: "Since we met..." / "Hmph..." / "...you've been"):
            # cada um é traduzido e desenhado no seu lugar, como numa scanlation
            for k, g in enumerate(gs):
                g.meta = {**base, "block": True, "block_index": k, "limits": block_limits(g, gs, balloons[i].box)}
                out.append(g)

    loose = []
    for g in merge_stacked(group_lines(free)):
        x0, y0, x1, y1 = g.box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if not texts or any(inside(d, cx, cy, g.line_h) for d in texts):
            # texto fora de balão (narração, placa...). Se o modelo só detecta balões
            # (sem classe de texto), não dá pra filtrar ruído: mantém tudo.
            loose.append(g)
    out += drop_sfx(loose, inside_groups)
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


def fix_punct(text: str) -> str:
    """Reticências de mangá costumam ser lidas como ':' ou ';'. Fala de mangá quase nunca
    termina com dois-pontos, então ':' / ';' no fim (ou colado em '...') vira '...'."""
    t = re.sub(r"[.,;:]*[.;][.,;:]*", lambda m: m.group(0) if m.group(0) in (".", ";", "...") or len(m.group(0)) < 2 else "...", text)
    t = re.sub(r"\s*[:;]+\s*(\.{2,}|…)", "...", t)
    t = re.sub(r"\s*[:;]+\s*$", "...", t)
    t = re.sub(r"^\s*[,;:]+\s*", "", t)  # vírgula/ponto-e-vírgula solto no começo é sujeira do OCR
    return t


def normalize_text(text: str) -> tuple[str, bool]:
    """Mangá em inglês costuma ser TODO EM MAIÚSCULAS; tradutores vão melhor com caixa normal.
    (Também conserta caixa embaralhada do OCR, tipo "OF ThE SAME".)"""
    text = fix_punct(text)
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.5:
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
        # só temos a caixa do detector: o balão é a região branca onde estão AS LINHAS DESTE
        # balão (não a maior: com balões sobrepostos, a maior pode ser o vizinho).
        # (funciona mesmo com balão cortado pela borda do painel, porque recortamos na caixa)
        n, lab, st, _ = cv2.connectedComponentsWithStats((gray > 200).astype(np.uint8), connectivity=4)
        if n <= 1:
            return None
        votes = np.zeros(n, np.int64)
        for ln in b.lines:
            pad = int(ln.h * 0.6)
            win = lab[max(0, ln.y0 - ly - pad):max(0, ln.y1 - ly + pad), max(0, ln.x0 - lx - pad):max(0, ln.x1 - lx + pad)]
            votes += np.bincount(win.ravel(), minlength=n)[:n]
        votes[0] = 0
        i = int(np.argmax(votes)) if votes.any() else 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] < 0.15 * lw * lh:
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
    # o que encosta na borda do balão é contorno (ex.: o de um balão vizinho sobreposto), não letra
    edge = cv2.bitwise_xor(interior, cv2.erode(interior, np.ones((5, 5), np.uint8)))
    touching = set(np.unique(hl[edge > 0]).tolist())
    erase = np.zeros_like(interior)
    for i in range(1, n):
        if i in touching:
            continue
        if hs[i, 3] <= 2.5 * b.line_h and hs[i, 2] <= 0.95 * lw:  # tamanho de letra, não arte
            erase[hl == i] = 255
    # o que está dentro de uma linha que o OCR leu é texto com certeza, mesmo encostando na borda
    lines_mask = np.zeros_like(interior)
    for ln in b.lines:
        cv2.rectangle(lines_mask, (ln.x0 - lx - 2, ln.y0 - ly - 2), (ln.x1 - lx + 2, ln.y1 - ly + 2), 255, -1)
    erase = cv2.bitwise_or(erase, cv2.bitwise_and(holes, lines_mask))
    erase = cv2.bitwise_and(cv2.dilate(erase, np.ones((3, 3), np.uint8)), interior)
    color = np.median(region[white > 0], axis=0).astype(np.uint8)
    region[erase > 0] = color
    b.bg = tuple(int(c) for c in color)
    b.meta["interior"] = interior  # formato do balão (recortado no rect), usado no desenho
    return True


def white_core_text(img: np.ndarray, b: Bubble) -> bool:
    """A letra é BRANCA (com contorno preto)? Mede a fração da linha que é branco preso dentro
    de contorno escuro. Letra preta (em balão ou com halo branco) dá ~0.00-0.07; letra branca
    contornada dá ~0.18-0.26."""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    vals = []
    for ln in b.lines:
        crop = gray[max(0, ln.y0):min(H, ln.y1), max(0, ln.x0):min(W, ln.x1)]
        if crop.size < 20:
            continue
        n, lab = cv2.connectedComponents((crop >= 90).astype(np.uint8), connectivity=4)
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        vals.append(float((~np.isin(lab, border) & (crop > 170)).mean()))
    return bool(vals) and float(np.median(vals)) > 0.12


def balloon_is_fake(img: np.ndarray, b: Bubble) -> bool:
    """A "caixa de balão" do detector é mesmo um balão de fala? Num balão de verdade, dos
    dois lados de cada linha de texto tem papel branco. Numa narração sobre o desenho tem
    desenho (mesmo que com brilhos brancos, que enganavam o teste antigo de "quanto branco")."""
    H, W = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    fracs = []
    for ln in b.lines:
        pad = max(4, int(ln.h * 0.6))
        y0, y1 = max(0, ln.y0), min(H, ln.y1)
        sides = []
        for x0, x1 in ((ln.x0 - pad, ln.x0 - pad // 3), (ln.x1 + pad // 3, ln.x1 + pad)):
            x0, x1 = max(0, x0), min(W, x1)
            if x1 > x0 and y1 > y0:
                sides.append(gray[y0:y1, x0:x1].ravel())
        if sides:
            fracs.append(float((np.concatenate(sides) > 200).mean()))
    if not fracs:
        return True
    return float(np.median(fracs)) < 0.6


def clean_loose(img: np.ndarray, mask: np.ndarray, b: Bubble, ring_of) -> None:
    """Texto fora de balão (narração, legenda).
    - Fundo liso (painel preto/branco): pinta a área do bloco com a cor do fundo.
    - Sobre o desenho: marca a área do bloco pra reconstrução (inpainting), em vez de pintar
      um retângulo de cor média (que deixava manchas). O texto novo vai por cima, com contorno."""
    H, W = img.shape[:2]
    bx0, by0, bx1, by1 = b.box
    h = b.line_h
    for padx, pady in ((int(h * 0.9), int(h * 0.3)), (int(h * 0.3), int(h * 0.3))):
        x0, y0 = max(0, bx0 - max(3, padx)), max(0, by0 - max(3, pady))
        x1, y1 = min(W, bx1 + max(3, padx)), min(H, by1 + max(3, pady))
        ring = ring_of(x0, y0, x1, y1)
        if ring.std(axis=0).mean() < 10:
            color = np.median(ring, axis=0)
            img[y0:y1, x0:x1] = color.astype(np.uint8)
            b.bg = tuple(int(c) for c in color)
            return
    # sobre arte: a área do bloco inteiro (pega linha que o OCR perdeu e o contorno das letras)
    px, py = max(3, int(h * 0.5)), max(3, int(h * 0.35))
    x0, y0, x1, y1 = max(0, bx0 - px), max(0, by0 - py), min(W, bx1 + px), min(H, by1 + py)
    mask[y0:y1, x0:x1] = 255
    b.bg = (0, 0, 0)
    b.meta["busy"] = True  # desenho por trás: texto vai branco com contorno preto


def clean_text(img: np.ndarray, bubbles: list[Bubble], labels: np.ndarray | None = None) -> np.ndarray:
    """Apaga o texto original. Fundo liso (balão branco) -> preenche; fundo com arte -> inpainting."""
    for b in bubbles:  # cor da letra original (antes de apagar qualquer coisa)
        b.meta["white_text"] = white_core_text(img, b)
    img = img.copy()
    H, W = img.shape[:2]
    mask = np.zeros((H, W), np.uint8)
    done = set()
    for b in bubbles:
        if "rect" not in b.meta:
            continue
        # testa ANTES de limpar: o halo branco em volta de letras (ou um brilho branco) "passa"
        # como interior de balão; num balão de verdade há papel branco largo dos lados do texto
        fake = b.meta.get("white_text") or balloon_is_fake(img, b)
        if not fake and clean_balloon(img, b, labels):
            done.add(id(b))
        elif fake or balloon_is_fake(img, b):
            # o detector marcou como balão, mas não há balão branco ali (ex.: narração sobre o
            # desenho): trata como texto solto (inpainting + letra branca com contorno)
            for k in ("rect", "mask", "interior", "limits", "block", "block_index"):
                b.meta.pop(k, None)

    def ring_of(x0, y0, x1, y1):
        return np.concatenate(
            [img[y0, x0:x1], img[y1 - 1, x0:x1], img[y0:y1, x0], img[y0:y1, x1 - 1]]
        ).astype(np.float32)

    for b in bubbles:
        if id(b) in done:
            continue
        if "rect" not in b.meta:
            clean_loose(img, mask, b, ring_of)
            continue
        # 1) balão inteiro: se a borda em volta do bloco de texto é lisa, apaga tudo
        #    (pega também letras soltas que o OCR não detectou, tipo um "I" isolado)
        bx0, by0, bx1, by1 = b.box
        ring = None
        # tenta primeiro com margem lateral larga (pega reticências que o OCR deixou fora da
        # caixa, tipo o "..." antes de "AND"); se a borda não for lisa, tenta a margem justa
        for padx, pady in ((max(4, int(b.line_h * 0.9)), max(3, int(b.line_h * 0.3))),
                           (max(3, int(b.line_h * 0.3)), max(3, int(b.line_h * 0.3)))):
            x0, y0, x1, y1 = max(0, bx0 - padx), max(0, by0 - pady), min(W, bx1 + padx), min(H, by1 + pady)
            ring = ring_of(x0, y0, x1, y1)
            if ring.std(axis=0).mean() < 12:
                break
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


LINE_SPACING = 1.08


@lru_cache(maxsize=1)
def _hyphenator():
    try:
        import pyphen

        return pyphen.Pyphen(lang="pt_BR")
    except Exception:  # noqa: BLE001
        return None


def _hyphen_split(word: str, font, avail: float) -> tuple[str, str] | None:
    """Quebra a palavra com hífen (regras do português) no maior pedaço que cabe em avail."""
    dic = _hyphenator()
    m = re.match(r"^(\W*)(\w+)(\W*)$", word)
    if not dic or not m or len(m.group(2)) < 7:
        return None
    pre, core, post = m.groups()
    for pos in sorted(dic.positions(core.lower()), reverse=True):
        if pos < 3 or len(core) - pos < 3:
            continue
        head = pre + core[:pos] + "-"
        if font.getlength(head) <= avail:
            return head, core[pos:] + post
    return None


def wrap_widths(words: list[str], font, widths: list[float], hyphenate: bool = True) -> list[str] | None:
    """Distribui as palavras em len(widths) linhas, cada uma com sua largura máxima
    (linhas do meio do balão são mais largas). Devolve None se não couber."""
    words = list(words)
    lines: list[str] = []
    for w in widths:
        cur = ""
        while words:
            word = words[0]
            test = f"{cur} {word}".strip()
            if font.getlength(test) <= w:
                cur = test
                words.pop(0)
                continue
            # não coube: hifeniza só se a palavra sozinha não cabe na linha, ou se ela é bem
            # longa e a linha ficaria quase vazia (palavra curta nunca é quebrada à toa)
            avail = w - (font.getlength(cur + " ") if cur else 0)
            letters = sum(c.isalpha() for c in word)
            if hyphenate and (font.getlength(word) > w or (letters >= 10 and font.getlength(cur) < 0.35 * w)):
                split = _hyphen_split(word, font, avail)
                if split:
                    cur = f"{cur} {split[0]}".strip()
                    words[0] = split[1]
            break
        if not cur:
            return None  # nem uma palavra coube nesta linha
        lines.append(cur)
        if not words:
            return lines
    return None


def wrap(text: str, font, max_w: float) -> list[str]:
    """Quebra em linhas de largura fixa (texto fora de balão)."""
    words = text.split()
    for n in range(1, len(words) + 2):
        res = wrap_widths(words, font, [max_w] * n)
        if res:
            return res
    return words  # palavra maior que a caixa: uma por linha


def fit_text(text: str, box_w: int, box_h: int, start: int, min_size: int = 9):
    words = text.split()
    for hyphenate in (False, True):  # primeiro tenta sem quebrar palavras
        for size in range(max(start, min_size), min_size - 1, -1):
            font = load_font(size)
            lh = size * LINE_SPACING
            lines = None
            for n in range(1, len(words) + 1):
                lines = wrap_widths(words, font, [box_w] * n, hyphenate)
                if lines:
                    break
            if lines and lh * len(lines) <= box_h and all(font.getlength(l) <= box_w for l in lines):
                return font, lines, lh
    font = load_font(min_size)
    return font, wrap(text, font, box_w), min_size * LINE_SPACING


class BalloonShape:
    """Largura disponível em cada altura do balão, a partir do formato real (máscara) ou,
    na falta dele, de uma elipse dentro do retângulo."""

    def __init__(self, b: Bubble):
        lx, ly, lw, lh = b.meta["rect"]
        self.lx, self.ly, self.lw, self.lh = lx, ly, lw, lh
        self.mask = b.meta.get("interior")
        if self.mask is not None and (self.mask > 0).sum() > 50:
            # ponto mais "dentro" do balão (ignora o rabinho): centro do texto
            # moldura de zeros: a borda da imagem conta como fim do balão (balão cortado pela
            # borda tem o texto centralizado na parte visível)
            padded = cv2.copyMakeBorder((self.mask > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            dist = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
            yy, xx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            self.cx, self.cy = lx + float(xx), ly + float(yy)
        else:
            self.mask = None
            self.cx, self.cy = lx + lw / 2, ly + lh / 2
        self.limits = b.meta.get("limits")
        if self.limits:  # bloco: fica no lugar do texto original, sem invadir os vizinhos
            bx0, by0, bx1, by1 = b.box
            self.cx, self.cy = (bx0 + bx1) / 2, (by0 + by1) / 2

    def half_width(self, y0: float, y1: float) -> float:
        hw = self._half_width(y0, y1)
        if self.limits:
            xmin, ymin, xmax, ymax = self.limits
            if y0 < ymin or y1 > ymax:
                return 0.0
            hw = min(hw, self.cx - xmin, xmax - self.cx)
        return hw

    def _half_width(self, y0: float, y1: float) -> float:
        """Meia-largura livre em volta de cx, no pior ponto da faixa [y0, y1]."""
        if self.mask is None:
            a, bb = self.lw / 2 * 0.92, self.lh / 2 * 0.92
            worst = max(abs(y0 - self.cy), abs(y1 - self.cy))
            return 0.0 if worst >= bb else a * float(np.sqrt(1 - (worst / bb) ** 2))
        r0 = int(np.floor(y0 - self.ly))
        r1 = int(np.ceil(y1 - self.ly))
        if r0 < 0 or r1 > self.mask.shape[0]:
            return 0.0
        cxr = int(round(self.cx - self.lx))
        best = None
        for r in range(r0, r1):
            row = self.mask[r] > 0
            if not row[cxr]:
                return 0.0
            left = cxr - (np.flatnonzero(~row[:cxr + 1])[-1] if (~row[:cxr + 1]).any() else -1) - 1
            right = (np.flatnonzero(~row[cxr:])[0] if (~row[cxr:]).any() else len(row) - cxr) - 1
            hw = float(min(left, right))
            best = hw if best is None else min(best, hw)
        return best or 0.0


def fit_in_balloon(text: str, shape: BalloonShape, start: int, min_size: int = 9):
    """Maior fonte em que o texto cabe acompanhando o formato do balão (linhas do meio mais
    largas, de cima e de baixo mais curtas). Devolve (font, linhas, lh, topo) ou None."""
    words = text.split()
    start = max(start, min_size)
    # 1ª passada: sem hífen, aceitando diminuir a fonte até 70%; 2ª: com hífen, até o mínimo
    passes = [(False, max(min_size, int(start * 0.55))), (True, min_size)]
    for hyphenate, smallest in passes:
        for size in range(start, smallest - 1, -1):
            font = load_font(size)
            lh = size * LINE_SPACING
            pad = max(1.5, size * 0.12)
            for n in range(1, len(words) + 2):
                top = shape.cy - n * lh / 2
                widths = [2 * (shape.half_width(top + i * lh, top + (i + 1) * lh) - pad) for i in range(n)]
                if min(widths) < size * 1.5:
                    break  # mais linhas já saem do balão
                lines = wrap_widths(words, font, widths, hyphenate)
                if lines:
                    return font, lines, lh, top
    return None


def render(img: Image.Image, bubbles: list[Bubble]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    W, H = img.size
    for b in bubbles:
        text = b.translation.strip()
        if not text:
            continue
        text = fix_punct(text)
        if b.was_upper or os.getenv("TEXT_CASE", "upper") == "upper":
            text = text.upper()  # scanlation brasileira: tudo em maiúsculas
        text = re.sub(r"(^|\s)(\.{2,}|…)\s+(?=\w)", r"\1\2", text)  # "... palavra" -> "...palavra"
        text = re.sub(r"(?<=\w)\s+(\.{2,}|…)", r"\1", text)  # "palavra ..." -> "palavra..."
        text = re.sub(r"\.{3,}", "…", text)  # reticências num caractere só (não "gruda" com o traço grosso)
        start = int(b.line_h * 1.2)  # a Comic Neue parece menor que as fontes de mangá no mesmo tamanho
        fitted = None
        shape = None
        if "rect" in b.meta:
            shape = BalloonShape(b)
            fitted = fit_in_balloon(text, shape, start, min_size=7)
            cx = shape.cx
        if fitted:
            font, lines, lh, top = fitted
        else:
            # texto fora de balão (ou balão estranho): caixa retangular com folga
            x0, y0, x1, y1 = b.box
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            bw = min(W, int((x1 - x0) * 1.2) + 6)
            bh = min(H, int((y1 - y0) * 1.3) + 6)
            if shape is not None:
                # nunca maior que o próprio balão (antes podia vazar pro balão vizinho)
                lx, ly, lw, lh_ = b.meta["rect"]
                cx, cy = shape.cx, shape.cy
                bw, bh = int(lw * 0.75), int(lh_ * 0.75)
                if shape.limits:
                    xmin, ymin, xmax, ymax = shape.limits
                    bx0, by0, bx1, by1 = b.box
                    bw = int(min(bw, xmax - xmin, (bx1 - bx0) * 1.25 + 4))
                    bh = int(min(bh, ymax - ymin, (by1 - by0) * 1.6 + 4))
            # texto solto não pode ficar minúsculo: mínimo de ~80% da letra original
            min_sz = 7 if shape is not None else max(9, int(b.line_h * 0.8))
            font, lines, lh = fit_text(text, bw, bh, start=max(start, min_sz), min_size=min_sz)
            top = cy - lh * len(lines) / 2
        lum = 0.299 * b.bg[0] + 0.587 * b.bg[1] + 0.114 * b.bg[2]
        fill = (0, 0, 0) if lum > 128 else (255, 255, 255)
        # contorno na cor do texto = letra mais grossa, como no letreiramento de mangá
        bold = 1 if font.size >= 16 else 0
        stroke_w, stroke_fill = bold, fill
        if b.meta.get("busy"):  # sobre o desenho: mesmo estilo do original, com contorno grosso
            stroke_w = max(2, round(font.size * 0.14))
            if b.meta.get("white_text"):  # letra branca com contorno preto
                fill, stroke_fill = (255, 255, 255), (0, 0, 0)
            else:  # letra preta com halo branco (o mais comum em narração de mangá)
                fill, stroke_fill = (0, 0, 0), (255, 255, 255)
        limits = shape.limits if shape is not None else None
        for i, line in enumerate(lines):
            tw = font.getlength(line)
            if limits:  # bloco: não sai da área dele
                cx_line = min(max(limits[0] + tw / 2, cx), limits[2] - tw / 2)
            else:
                cx_line = cx
            x = min(max(2 + tw / 2, cx_line), W - tw / 2 - 2)
            draw.text(
                (x, top + (i + 0.5) * lh), line, font=font, fill=fill, anchor="mm",
                stroke_width=stroke_w, stroke_fill=stroke_fill,
            )
    return img


# ---------------------------------------------------------------- tudo junto


def collapse_duplicate_blocks(bubbles: list[Bubble]) -> list[Bubble]:
    """Se o modelo devolveu a mesma frase (ou uma contendo a outra) pra blocos do mesmo balão,
    ele se confundiu: junta os blocos num texto só, centralizado no balão."""
    by_rect: dict[tuple, list[Bubble]] = {}
    for b in bubbles:
        if b.meta.get("block"):
            by_rect.setdefault(tuple(b.meta["rect"]), []).append(b)
    out = list(bubbles)
    for rect, bs in by_rect.items():
        tr = [re.sub(r"[^a-z0-9 ]", "", (b.translation or "").lower()).strip() for b in bs]
        dup = any(
            a and c and (a == c or (len(min(a, c, key=len)) >= 12 and (a in c or c in a)))
            for i, a in enumerate(tr) for c in tr[i + 1:]
        )
        if not dup:
            continue
        logging.getLogger("tradutor").info("  blocos repetidos num balão: juntando em um texto só")
        merged = make_bubble([ln for b in bs for ln in b.lines])
        merged.meta = {"rect": bs[0].meta["rect"], "mask": bs[0].meta.get("mask")}
        merged.translation = max((b.translation for b in bs if b.translation), key=len)
        merged.was_upper = any(b.was_upper for b in bs)
        first = out.index(bs[0])
        out = [b for b in out if b not in bs]
        out.insert(min(first, len(out)), merged)
    return out


def same_text(a: str, b: str) -> bool:
    norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())  # noqa: E731
    return norm(a) == norm(b)


_EN_WORDS = set(
    "the you i a an to is are we and of it that be me my your not what this in on for with must "
    "will can don't i'm it's he she they was were have has do so but all no yes just from our "
    "us there here why how who where when never always please thank thanks".split()
)


def untranslated(pt: str, en: str) -> bool:
    """A "tradução" é o próprio inglês? (Só conta se tiver palavras em inglês: "Midna..." não.)"""
    if not same_text(pt, en):
        return False
    words = re.findall(r"[a-z']+", en.lower())
    return any(w in _EN_WORDS for w in words)


def save_debug(folder: str, img: np.ndarray, lines: list[Line], dets, bubbles: list[Bubble]) -> None:
    """Imagem de diagnóstico: vermelho = detector, verde = balão usado, azul = linhas do OCR,
    número = ordem do balão no log."""
    import time

    os.makedirs(folder, exist_ok=True)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for ln in lines:
        d.rectangle([ln.x0, ln.y0, ln.x1, ln.y1], outline=(0, 90, 255), width=2)
    for det in dets or []:
        d.rectangle(list(det.box), outline=(230, 0, 0), width=3)
        d.text((det.box[0] + 3, det.box[1] + 3), f"{det.kind} {det.score:.2f}", fill=(230, 0, 0), font=load_font(14))
    for i, b in enumerate(bubbles, 1):
        if "rect" in b.meta:
            x, y, w, h = b.meta["rect"]
            d.rectangle([x, y, x + w, y + h], outline=(0, 170, 0), width=2)
        x0, y0, _, _ = b.box
        d.text((x0, max(0, y0 - 26)), f"[{i}]", fill=(0, 140, 0), font=load_font(24))
    path = os.path.join(folder, time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.png")
    pil.save(path)
    logging.getLogger("tradutor").info("  diagnóstico salvo em %s", path)


def ocr_scale(reader) -> float:
    """Com leitura por visão, o EasyOCR só precisa ACHAR o texto: dá pra procurar numa imagem
    menor (75%). Sem ela, ele também lê, então usa o tamanho original. OCR_SCALE muda isso."""
    env = os.getenv("OCR_SCALE")
    if env:
        return float(env)
    return 0.75 if reader else 1.0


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
    dets = detector.detect(arr) if (detector and groups) else []
    bubbles = attach_detected(lines, dets) if dets else None
    lap("detector")
    if bubbles is None:  # sem detector (ou ele não achou nada): detecção pelo branco do balão
        bubbles, labels = attach_balloons(arr, groups)

    if context and context.get("glossary") and bubbles:
        # só os termos que aparecem na página: o modelo não "encaixa" termo onde não deve
        page_text = " ".join(b.text for b in bubbles).lower()
        context = {**context, "glossary": {k: v for k, v in context["glossary"].items() if k.lower() in page_text}}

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

    log = logging.getLogger("tradutor")
    if bubbles:
        for b in bubbles:  # "tradução" igual ao inglês = o modelo não traduziu: tenta de novo
            if b.translation and untranslated(b.translation, b.text):
                b.translation = ""
        todo = [b for b in bubbles if not b.translation]  # o que ainda falta traduzir
        if todo:
            if context and context.get("glossary"):  # refiltra com o texto já relido pelo modelo de visão
                page_text = " ".join(b.text for b in bubbles).lower()
                context = {**context, "glossary": {k: v for k, v in context["glossary"].items() if k.lower() in page_text}}
            for b, t in zip(todo, translator.translate([b.text for b in todo], context)):
                b.translation = t
            lap("traducao")
        bubbles = collapse_duplicate_blocks(bubbles)
        for i, b in enumerate(bubbles, 1):
            log.info("  [%d] %s -> %s", i, b.text, b.translation)
        if debug_dir := os.getenv("DEBUG_DIR"):
            save_debug(debug_dir, np.array(pil), lines, dets, bubbles)
        # balão que continuou sem tradução fica como no original (melhor que inglês redesenhado)
        # sem tradução, ou tradução idêntica ao original (nomes, "ZREE"...): fica como está.
        # Não há o que trocar, e redesenhar só arrisca estragar a arte em volta.
        failed = [b for b in bubbles if not b.translation or same_text(b.translation, b.text)]
        if failed:
            log.info("  %d balão(ões) ficaram no original (sem tradução ou iguais ao original)", len(failed))
        bubbles = [b for b in bubbles if b not in failed]
        arr = clean_text(arr, bubbles, labels)
        pil = render(Image.fromarray(arr), bubbles)
    out = io.BytesIO()
    pil.save(out, format="PNG")
    lap("desenho")
    logging.getLogger("tradutor").info(
        "  tempos: %s", " | ".join(f"{k} {v:.1f}s" for k, v in times.items())
    )
    return out.getvalue(), bubbles
