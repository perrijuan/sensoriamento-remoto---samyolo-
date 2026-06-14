"""
sam3_backend.py
===============
Wrapper do SAM 3.1 (Segment Anything Model 3.1) para segmentacao por:
  - PROMPT DE TEXTO  (conceito open-vocabulary, ex.: "sea", "trees")
  - PROMPT DE CAIXA  (bounding boxes vindas do YOLO)

Usamos a API do Ultralytics (`SAM3SemanticPredictor`), que e a forma mais limpa
de consumir o SAM 3 em Python e ja expoe `half=True` (FP16) -- essencial para
caber nos seus 7 GB de VRAM.

----------------------------------------------------------------------------
NOTA DE PORTABILIDADE
----------------------------------------------------------------------------
A API publica do SAM 3 e recente (final de 2025 / inicio de 2026) e os nomes
podem evoluir. TODA a interacao com a biblioteca esta isolada nesta classe.
Se um nome de metodo mudar, ajuste apenas AQUI. A alternativa oficial e usar o
repositorio facebookresearch/sam3 diretamente:

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    model = build_sam3_image_model()
    proc = Sam3Processor(model)
    state = proc.set_image(image)
    out = proc.set_text_prompt(state=state, prompt="sea")
    masks, boxes, scores = out["masks"], out["boxes"], out["scores"]

Os checkpoints SAM 3.1 ficam em huggingface.co/facebook/sam3 (acesso restrito:
e preciso solicitar e fazer `huggingface-cli login`).
"""

from __future__ import annotations

import numpy as np


class SAM3Segmenter:
    """Encapsula o SAM 3.1 e devolve, por prompt, um MAPA DE CONFIANCA (H, W).

    O mapa de confianca e a uniao das mascaras de instancia retornadas pelo
    modelo, onde cada pixel recebe a MAIOR pontuacao entre as instancias que o
    cobrem. Isso transforma a saida de instancias do SAM numa camada semantica
    pronta para a fusao multi-classe feita no pipeline.
    """

    def __init__(self, weights: str, conf: float, half: bool, device: str):
        self.weights = weights
        self.conf = conf
        self.half = half and device == "cuda"  # FP16 so faz sentido em GPU
        self.device = device
        self._predictor = None  # carregamento preguicoso (lazy)

    # ------------------------------------------------------------------ setup
    def _ensure_loaded(self):
        """Instancia o predictor do Ultralytics sob demanda (economiza memoria)."""
        if self._predictor is not None:
            return
        from ultralytics.models.sam import SAM3SemanticPredictor

        overrides = dict(
            conf=self.conf,
            task="segment",
            mode="predict",
            model=self.weights,
            half=self.half,
            device=self.device,
            verbose=False,
        )
        self._predictor = SAM3SemanticPredictor(overrides=overrides)

    # --------------------------------------------------------------- imagem
    def set_image(self, rgb: np.ndarray) -> None:
        """Define a imagem atual (RGB uint8, HxWx3) e extrai features UMA vez.

        Reaproveitar as features entre varios prompts de texto/box do mesmo tile
        e o principal truque de performance recomendado pela documentacao.
        """
        self._ensure_loaded()
        self._predictor.set_image(rgb)
        self._img_hw = rgb.shape[:2]

    # ----------------------------------------------------------- prompts
    def segment_text(self, prompts: list[str]) -> np.ndarray:
        """Segmenta por uma ou mais frases de texto. Retorna confianca (H, W) f32.

        As frases sao tratadas como sinonimos da MESMA classe: tomamos o maximo
        elemento-a-elemento entre os mapas de cada frase (aumenta o recall).
        """
        conf_map = np.zeros(self._img_hw, dtype=np.float32)
        for phrase in prompts:
            results = self._predictor(text=[phrase])
            conf_map = np.maximum(conf_map, self._results_to_confmap(results))
        return conf_map

    def segment_boxes(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        """Segmenta a partir de caixas (N,4) em xyxy. Retorna confianca (H, W).

        Usado no modo "yolo"/"hybrid": as caixas vem do detector YOLO.
        """
        if boxes_xyxy is None or len(boxes_xyxy) == 0:
            return np.zeros(self._img_hw, dtype=np.float32)
        results = self._predictor(bboxes=boxes_xyxy.tolist())
        return self._results_to_confmap(results)

    # --------------------------------------------------------- helpers
    def _results_to_confmap(self, results) -> np.ndarray:
        """Converte o objeto Results do Ultralytics num mapa de confianca (H, W).

        Para cada mascara de instancia, "pinta" sua area com o score da instancia,
        mantendo o maximo onde houver sobreposicao.
        """
        H, W = self._img_hw
        conf_map = np.zeros((H, W), dtype=np.float32)

        # Ultralytics retorna uma lista de Results (1 por imagem). Pegamos o 1o.
        res = results[0] if isinstance(results, (list, tuple)) else results
        if getattr(res, "masks", None) is None or res.masks is None:
            return conf_map

        masks = res.masks.data  # tensor (N, h, w) na escala da inferencia
        # scores das instancias (confianca). Caso ausente, usa 1.0.
        if getattr(res, "boxes", None) is not None and res.boxes is not None \
                and getattr(res.boxes, "conf", None) is not None:
            scores = res.boxes.conf.detach().cpu().numpy()
        else:
            scores = np.ones(len(masks), dtype=np.float32)

        masks_np = masks.detach().cpu().numpy()
        for i in range(masks_np.shape[0]):
            m = masks_np[i]
            if m.shape != (H, W):
                # redimensiona a mascara para a grade original do tile, se preciso
                import cv2
                m = cv2.resize(m.astype(np.float32), (W, H),
                               interpolation=cv2.INTER_NEAREST)
            binm = m > 0.5
            s = float(scores[i]) if i < len(scores) else 1.0
            np.maximum(conf_map, binm.astype(np.float32) * s, out=conf_map)
        return conf_map

    def free(self):
        """Libera memoria da GPU entre tiles/execucoes."""
        try:
            import torch
            if self.device == "cuda":
                torch.cuda.empty_cache()
        except Exception:
            pass
