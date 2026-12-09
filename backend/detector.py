"""Detector de balões e texto com rede neural.

Escolha com variáveis de ambiente:
  BALLOON_MODEL=caminho/best.pt   -> usa o SEU modelo YOLO-seg treinado (tem prioridade)
  BALLOON_DETECTOR=rtdetr         -> modelo pronto ogkalu/comic-text-and-bubble-detector (padrão)
  BALLOON_DETECTOR=off            -> sem rede neural (detecção pelo branco do balão)
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("tradutor")


@dataclass
class Detection:
    kind: str  # "bubble" | "text_bubble" | "text_free"
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    score: float
    mask: np.ndarray | None = None  # máscara do tamanho da imagem (só modelos de segmentação)


def _kind_from_name(name: str) -> str:
    """Normaliza os nomes de classe de datasets diferentes."""
    n = name.lower()
    if "free" in n or "sfx" in n or "onomat" in n:
        return "text_free"
    if any(k in n for k in ("bubble", "balloon", "balao", "balão", "speech")):
        return "text_bubble" if n.startswith("text") else "bubble"
    if "text" in n:
        return "text_bubble"
    return "other"  # quadros/painéis ("comic", "panel", "frame") e classes desconhecidas: ignorados


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class RTDetrDetector:
    """Modelo pronto (Apache-2.0), treinado em ~11k páginas de mangá, webtoon e HQ ocidental."""

    name = "rtdetr"

    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        repo = os.getenv("RTDETR_REPO", "ogkalu/comic-text-and-bubble-detector")
        self.threshold = float(os.getenv("DETECTOR_THRESHOLD", "0.35"))
        self.device = _device()
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForObjectDetection.from_pretrained(repo).to(self.device).eval()
        self.torch = torch

    def detect(self, img: np.ndarray) -> list[Detection]:
        from PIL import Image

        H, W = img.shape[:2]
        inputs = self.processor(images=Image.fromarray(img), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        res = self.processor.post_process_object_detection(
            outputs, target_sizes=self.torch.tensor([[H, W]]), threshold=self.threshold
        )[0]
        out = []
        for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
            x0, y0, x1, y1 = (int(round(v)) for v in box.tolist())
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            kind = _kind_from_name(self.model.config.id2label[int(label)])
            if kind != "other":
                out.append(Detection(kind, (x0, y0, x1, y1), float(score)))
        return out


class YoloSegDetector:
    """O seu modelo treinado no Colab (ultralytics YOLO-seg). Devolve máscaras de verdade."""

    name = "yolo"

    def __init__(self, path: str):
        from ultralytics import YOLO

        self.model = YOLO(path)
        self.conf = float(os.getenv("DETECTOR_THRESHOLD", "0.35"))
        self.imgsz = int(os.getenv("YOLO_IMGSZ", "1024"))

    def detect(self, img: np.ndarray) -> list[Detection]:
        H, W = img.shape[:2]
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)  # ultralytics espera BGR em arrays numpy
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        out = []
        polys = r.masks.xy if r.masks is not None else [None] * len(r.boxes)
        for box, cls, score, poly in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist(), polys):
            kind = _kind_from_name(self.model.names[int(cls)])
            if kind == "other":
                continue
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            mask = None
            if poly is not None and len(poly) >= 3:
                mask = np.zeros((H, W), np.uint8)
                cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
            out.append(Detection(kind, (x0, y0, x1, y1), float(score), mask))
        return out


_detector = None
_loaded = False
_lock = threading.Lock()


def get_detector():
    """Carrega uma vez. Se falhar (sem internet, sem pacote), segue sem detector."""
    global _detector, _loaded
    with _lock:
        if _loaded:
            return _detector
        _loaded = True
        path = os.getenv("BALLOON_MODEL")
        choice = os.getenv("BALLOON_DETECTOR", "rtdetr").lower()
        try:
            if path:
                _detector = YoloSegDetector(path)
            elif choice == "rtdetr":
                _detector = RTDetrDetector()
        except Exception as e:  # noqa: BLE001
            log.warning("Detector de balões não carregou (%s); usando a detecção pelo branco do balão", e)
            _detector = None
        return _detector
