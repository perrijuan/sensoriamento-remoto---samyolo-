"""
blocks.py
=========
Divide a imagem de uma execucao em BLOCOS (grade linhas x colunas) e salva, para
cada bloco, dois recortes PNG:

    * o recorte RGB original                 -> bloco_rXX_cYY_rgb.png
    * o mesmo recorte com as classes em cima  -> bloco_rXX_cYY_overlay.png

Esses pares "antes/depois" sao o que o notebook marimo exibe lado a lado para
comparar visualmente a classificacao. Tambem devolve, por bloco, a contagem de
pixels (total, validos, classificados e por classe) para alimentar o SQLite.

Diferente do "tiling" (que existe para caber na VRAM), os blocos servem apenas
para INSPECAO/COMPARACAO da saida ja pronta.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from . import visualize


def _block_bounds(size: int, n: int) -> list[tuple[int, int]]:
    """Divide um eixo de `size` pixels em `n` faixas contiguas ~iguais."""
    edges = np.linspace(0, size, n + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(n)]


def export_blocks(
    rgb: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
    colormap: dict[int, tuple[int, int, int]],
    grid: tuple[int, int],
    out_dir: str,
    alpha: float = 0.5,
) -> list[dict[str, Any]]:
    """Recorta `rgb`/overlay numa grade `grid=(linhas, colunas)` e salva os PNGs.

    Retorna uma lista de dicts (um por bloco) com caminhos e metricas, pronta
    para `database.ExperimentDB.add_blocks`.
    """
    os.makedirs(out_dir, exist_ok=True)
    H, W = label.shape
    rows, cols = grid

    overlay_full = visualize.overlay(rgb, label, colormap, alpha=alpha)
    class_ids = list(colormap.keys())

    row_bounds = _block_bounds(H, rows)
    col_bounds = _block_bounds(W, cols)

    blocks: list[dict[str, Any]] = []
    idx = 0
    for r, (y0, y1) in enumerate(row_bounds):
        for c, (x0, x1) in enumerate(col_bounds):
            rgb_crop = rgb[y0:y1, x0:x1]
            ov_crop = overlay_full[y0:y1, x0:x1]
            lab_crop = label[y0:y1, x0:x1]
            val_crop = valid[y0:y1, x0:x1]

            rgb_path = os.path.join(out_dir, f"bloco_r{r}_c{c}_rgb.png")
            ov_path = os.path.join(out_dir, f"bloco_r{r}_c{c}_overlay.png")
            visualize.save_png(rgb_path, rgb_crop)
            visualize.save_png(ov_path, ov_crop)

            class_pixels = {
                cid: int((lab_crop == cid).sum())
                for cid in class_ids if cid != 0
            }
            blocks.append({
                "block_index": idx,
                "row": r, "col": c,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "rgb_path": os.path.abspath(rgb_path),
                "overlay_path": os.path.abspath(ov_path),
                "valid_px": int(val_crop.sum()),
                "total_px": int(lab_crop.size),
                "classified_px": int((lab_crop > 0).sum()),
                "class_pixels": class_pixels,
            })
            idx += 1
    return blocks
