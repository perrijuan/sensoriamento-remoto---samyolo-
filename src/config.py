"""
config.py
=========
Carrega e valida o arquivo de configuracao YAML do pipeline.

A configuracao e exposta como um simples dicionario aninhado mais alguns
helpers (ex.: resolucao do device de hardware). Mantemos a validacao leve e
explicita para que mensagens de erro sejam claras para o usuario final.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import yaml


@dataclass
class ClassSpec:
    """Especificacao de uma classe a ser segmentada (vinda do bloco `classes`)."""
    id: int
    name: str
    color: tuple[int, int, int]
    method: str               # "text" | "yolo" | "hybrid"
    prompts: list[str] = field(default_factory=list)
    yolo_classes: list[str] = field(default_factory=list)


def _resolve_device(requested: str) -> str:
    """Resolve "auto" para "cuda" ou "cpu" conforme a disponibilidade real."""
    if requested != "auto":
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        # torch ainda nao instalado -> assume cpu; o pipeline avisara depois.
        return "cpu"


class Config:
    """Wrapper tipado sobre o dicionario de configuracao.

    Uso:
        cfg = Config.load("config.yaml")
        cfg.input_path, cfg.classes, cfg.device ...
    """

    def __init__(self, raw: dict[str, Any], base_dir: str):
        self.raw = raw
        self.base_dir = base_dir  # diretorio do YAML, para resolver caminhos relativos

        # --- IO ---------------------------------------------------------------
        io = raw["io"]
        self.input: str | None = io.get("input")
        self.band_files: list[str] = io.get("band_files") or []
        self.output_dir: str = self._abs(io["output_dir"])

        # --- Bandas -----------------------------------------------------------
        b = raw["bands"]
        self.rgb_bands: list[int] = list(b["rgb"])
        self.stretch_percentiles: tuple[float, float] = tuple(b.get("stretch_percentiles", [2, 98]))
        self.respect_nodata: bool = bool(b.get("respect_nodata", True))

        # --- Classes ----------------------------------------------------------
        self.classes: list[ClassSpec] = [
            ClassSpec(
                id=int(c["id"]),
                name=c["name"],
                color=tuple(c["color"]),
                method=c.get("method", "text"),
                prompts=list(c.get("prompts", [])),
                yolo_classes=list(c.get("yolo_classes", [])),
            )
            for c in raw["classes"]
        ]
        self.conflict: str = raw.get("conflict", "by_score")

        # --- Modelos ----------------------------------------------------------
        m = raw["models"]
        self.sam_weights: str = m["sam3"]["weights"]
        self.sam_conf: float = float(m["sam3"].get("conf", 0.25))
        self.sam_half: bool = bool(m["sam3"].get("half", True))

        self.yolo_enabled: bool = bool(m["yolo"].get("enabled", True))
        self.yolo_weights: str = m["yolo"]["weights"]
        self.yolo_conf: float = float(m["yolo"].get("conf", 0.25))
        self.yolo_imgsz: int = int(m["yolo"].get("imgsz", 1024))
        self.yolo_half: bool = bool(m["yolo"].get("half", True))

        # --- Tiling -----------------------------------------------------------
        t = raw["tiling"]
        self.tile_size: int = int(t.get("tile_size", 1024))
        self.overlap: int = int(t.get("overlap", 128))
        self.skip_empty: bool = bool(t.get("skip_empty", True))

        # --- Pos-processamento ------------------------------------------------
        p = raw["postprocess"]
        self.min_area_px: int = int(p.get("min_area_px", 0))
        self.morph_close: int = int(p.get("morph_close", 0))
        self.vectorize: bool = bool(p.get("vectorize", True))
        self.save_overlay: bool = bool(p.get("save_overlay", True))
        self.save_per_class: bool = bool(p.get("save_per_class", False))

        # --- Hardware ---------------------------------------------------------
        self.device: str = _resolve_device(raw.get("device", "auto"))

        # --- Comparacao por blocos + banco + notebook -------------------------
        comp = raw.get("comparacao", {}) or {}
        self.compare_enabled: bool = bool(comp.get("enabled", True))
        grid = comp.get("grid", [4, 4])
        self.grid: tuple[int, int] = (int(grid[0]), int(grid[1]))
        self.db_path: str = self._abs(comp.get("db_path", "saida/experimentos.db"))
        self.notebook_path: str = self._abs(comp.get("notebook", "saida/comparar.py"))
        self.overlay_alpha: float = float(comp.get("overlay_alpha", 0.5))

        self._validate()

    # ------------------------------------------------------------------ helpers
    def _abs(self, path: str) -> str:
        """Resolve um caminho relativo ao diretorio do arquivo de config."""
        if os.path.isabs(path):
            return path
        return os.path.normpath(os.path.join(self.base_dir, path))

    @property
    def input_path(self) -> str | None:
        return self._abs(self.input) if self.input else None

    @property
    def band_file_paths(self) -> list[str]:
        return [self._abs(p) for p in self.band_files]

    def _validate(self) -> None:
        if not self.band_files and not self.input:
            raise ValueError("Configure 'io.input' OU 'io.band_files'.")
        if len(self.rgb_bands) != 3:
            raise ValueError("'bands.rgb' deve ter exatamente 3 indices (R, G, B).")
        ids = [c.id for c in self.classes]
        if 0 in ids:
            raise ValueError("id de classe 0 e reservado para fundo; use ids >= 1.")
        if len(ids) != len(set(ids)):
            raise ValueError("ids de classe duplicados em 'classes'.")
        for c in self.classes:
            if c.method not in ("text", "yolo", "hybrid"):
                raise ValueError(f"classe '{c.name}': method invalido '{c.method}'.")
        if self.grid[0] < 1 or self.grid[1] < 1:
            raise ValueError("'comparacao.grid' deve ter linhas e colunas >= 1.")

    @staticmethod
    def load(path: str) -> "Config":
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return Config(raw, base_dir=os.path.dirname(os.path.abspath(path)))
