"""
yolo_backend.py
===============
Wrapper do detector YOLO (via Ultralytics). Seu papel no pipeline e gerar
*bounding boxes* rapidas que servem de PROMPT para o SAM 3.1 refinar a mascara.

Por que YOLO + SAM?
  - YOLO e barato e rapido: localiza objetos (instancias) em poucos ms.
  - O SAM, prompetado por caixa, produz uma mascara de borda precisa daquele
    objeto -- muito mais nitida que a mascara crua do YOLO-seg.
  - Rodar o SAM apenas onde o YOLO detectou reduz o trabalho e a VRAM.

IMPORTANTE (sensoriamento remoto):
  Um YOLO pre-treinado em COCO NAO conhece "predio"/"arvore" vistos de cima.
  Para resultados reais nessas classes, treine/baixe um YOLO do seu dominio
  (imagens aereas/orbitais) e aponte em `models.yolo.weights`. Enquanto isso, o
  modo "hybrid" continua funcionando porque combina YOLO com o prompt de texto
  do SAM (que cobre a classe mesmo sem caixas do YOLO).
"""

from __future__ import annotations

import numpy as np


class YOLODetector:
    """Detector YOLO leve que devolve caixas (xyxy) filtradas por classe."""

    def __init__(self, weights: str, conf: float, imgsz: int, half: bool, device: str):
        self.weights = weights
        self.conf = conf
        self.imgsz = imgsz
        self.half = half and device == "cuda"
        self.device = device
        self._model = None
        self._names: dict[int, str] = {}

    def _ensure_loaded(self):
        if self._model is not None:
            return
        from ultralytics import YOLO
        self._model = YOLO(self.weights)
        # mapa {indice: nome} das classes que ESTE modelo conhece
        self._names = dict(self._model.names)

    def detect(self, rgb: np.ndarray, keep_classes: list[str] | None = None) -> np.ndarray:
        """Detecta objetos no tile RGB e retorna caixas (N, 4) em xyxy (pixels).

        `keep_classes` -> lista de NOMES de classe do modelo YOLO a manter.
                          Vazio/None = mantem todas as deteccoes.
        """
        self._ensure_loaded()
        results = self._model.predict(
            rgb, conf=self.conf, imgsz=self.imgsz, half=self.half,
            device=self.device, verbose=False,
        )
        res = results[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32)

        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        cls_ids = res.boxes.cls.detach().cpu().numpy().astype(int)

        if keep_classes:
            wanted = {name.lower() for name in keep_classes}
            keep = np.array([
                self._names.get(int(c), "").lower() in wanted for c in cls_ids
            ], dtype=bool)
            xyxy = xyxy[keep]
        return xyxy.astype(np.float32)

    @property
    def class_names(self) -> dict[int, str]:
        self._ensure_loaded()
        return self._names
