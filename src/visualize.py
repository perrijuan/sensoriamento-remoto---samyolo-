"""
visualize.py
============
Geracao da visualizacao raster (PNG) com as mascaras de classe sobrepostas a
imagem RGB. Util para inspecao rapida fora do QGIS.
"""

from __future__ import annotations

import numpy as np


def colorize_label(label: np.ndarray, colormap: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Converte o raster de rotulos (H, W) numa imagem RGB colorida (H, W, 3)."""
    H, W = label.shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    for cid, color in colormap.items():
        out[label == cid] = color
    return out


def overlay(rgb: np.ndarray, label: np.ndarray,
            colormap: dict[int, tuple[int, int, int]], alpha: float = 0.5) -> np.ndarray:
    """Mistura a imagem RGB com a camada de classes colorida.

    `alpha` controla a opacidade das mascaras (0 = so imagem, 1 = so mascara).
    Pixels de fundo (id 0) mantem a imagem original.
    """
    color = colorize_label(label, colormap)
    mask = (label > 0)[..., None]
    blended = rgb.copy().astype(np.float32)
    blended = np.where(
        mask,
        (1 - alpha) * rgb.astype(np.float32) + alpha * color.astype(np.float32),
        blended,
    )
    return blended.astype(np.uint8)


def save_png(path: str, rgb: np.ndarray) -> None:
    """Salva um array RGB uint8 como PNG."""
    from PIL import Image
    Image.fromarray(rgb).save(path)
