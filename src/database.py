"""
database.py
===========
Banco de dados SQLite que registra CADA execucao do pipeline (cada "saida").

Para cada run sao gravados:
  * PARAMETROS  -> tudo que controla o experimento (entrada, tiling, modelos,
                   confiancas, device, pos-processamento...).
  * BANDAS      -> quais bandas do GeoTIFF viraram R, G e B.
  * METRICAS    -> pixels e percentual por classe (no total) e por bloco.
  * BLOCOS      -> a imagem foi dividida em blocos (ver `blocks.py`); cada bloco
                   guarda seu recorte RGB/overlay e suas metricas, para que o
                   notebook marimo possa compara-los lado a lado.

O mesmo arquivo .db ACUMULA varias execucoes -> e isso que permite comparar
experimentos diferentes (bandas/prompts/tiling distintos) no notebook.

Esquema (resumo):
    runs(run_id PK, timestamp, ...parametros..., metricas globais)
    run_bands(run_id FK, channel, band_index)
    run_classes(run_id FK, class_id, name, method, color, prompts, pixels, percent)
    run_blocks(run_id FK, block_index, row, col, x0, y0, x1, y1,
               rgb_path, overlay_path, valid_px, total_px, classified_px)
    run_block_classes(run_id FK, block_index, class_id, pixels)
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp       TEXT    NOT NULL,
    input_path      TEXT,
    output_dir      TEXT,
    width           INTEGER,
    height          INTEGER,
    band_count      INTEGER,
    crs             TEXT,
    stretch_lo      REAL,
    stretch_hi      REAL,
    respect_nodata  INTEGER,
    tile_size       INTEGER,
    overlap         INTEGER,
    skip_empty      INTEGER,
    n_tiles         INTEGER,
    sam_weights     TEXT,
    sam_conf        REAL,
    sam_half        INTEGER,
    yolo_enabled    INTEGER,
    yolo_weights    TEXT,
    yolo_conf       REAL,
    yolo_imgsz      INTEGER,
    conflict        TEXT,
    min_area_px     INTEGER,
    morph_close     INTEGER,
    device          TEXT,
    grid_rows       INTEGER,
    grid_cols       INTEGER,
    total_px        INTEGER,
    classified_px   INTEGER,
    classified_pct  REAL,
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS run_bands (
    run_id      INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    channel     TEXT    NOT NULL,          -- 'R' | 'G' | 'B'
    band_index  INTEGER NOT NULL           -- indice 1-based da banda no GeoTIFF
);

CREATE TABLE IF NOT EXISTS run_classes (
    run_id   INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    class_id INTEGER NOT NULL,
    name     TEXT,
    method   TEXT,
    color    TEXT,                         -- 'r,g,b'
    prompts  TEXT,                         -- prompts separados por '; '
    pixels   INTEGER,
    percent  REAL
);

CREATE TABLE IF NOT EXISTS run_blocks (
    run_id        INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    block_index   INTEGER NOT NULL,
    row           INTEGER NOT NULL,
    col           INTEGER NOT NULL,
    x0            INTEGER, y0 INTEGER, x1 INTEGER, y1 INTEGER,
    rgb_path      TEXT,
    overlay_path  TEXT,
    valid_px      INTEGER,
    total_px      INTEGER,
    classified_px INTEGER
);

CREATE TABLE IF NOT EXISTS run_block_classes (
    run_id      INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    block_index INTEGER NOT NULL,
    class_id    INTEGER NOT NULL,
    pixels      INTEGER
);
"""


class ExperimentDB:
    """Acesso ao banco de experimentos. Cria o esquema se ainda nao existir."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)) or ".", exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        self.conn.commit()

    # ------------------------------------------------------------------ runs
    def start_run(self, cfg, src, class_metrics: list[dict[str, Any]],
                  n_tiles: int, total_px: int, classified_px: int) -> int:
        """Insere a linha do run + bandas + metricas por classe. Retorna run_id."""
        plo, phi = cfg.stretch_percentiles
        cur = self.conn.execute(
            """INSERT INTO runs (
                timestamp, input_path, output_dir, width, height, band_count, crs,
                stretch_lo, stretch_hi, respect_nodata,
                tile_size, overlap, skip_empty, n_tiles,
                sam_weights, sam_conf, sam_half,
                yolo_enabled, yolo_weights, yolo_conf, yolo_imgsz,
                conflict, min_area_px, morph_close, device,
                grid_rows, grid_cols,
                total_px, classified_px, classified_pct, notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                cfg.input_path, cfg.output_dir, src.width, src.height,
                src.band_count, str(src.profile.get("crs")),
                float(plo), float(phi), int(cfg.respect_nodata),
                cfg.tile_size, cfg.overlap, int(cfg.skip_empty), n_tiles,
                cfg.sam_weights, cfg.sam_conf, int(cfg.sam_half),
                int(cfg.yolo_enabled), cfg.yolo_weights, cfg.yolo_conf, cfg.yolo_imgsz,
                cfg.conflict, cfg.min_area_px, cfg.morph_close, cfg.device,
                cfg.grid[0], cfg.grid[1],
                total_px, classified_px,
                (100.0 * classified_px / total_px) if total_px else 0.0,
                None,
            ),
        )
        run_id = int(cur.lastrowid)

        # bandas usadas (R, G, B)
        for ch, b in zip("RGB", cfg.rgb_bands):
            self.conn.execute(
                "INSERT INTO run_bands (run_id, channel, band_index) VALUES (?,?,?)",
                (run_id, ch, int(b)),
            )

        # metricas por classe
        for m in class_metrics:
            self.conn.execute(
                """INSERT INTO run_classes
                   (run_id, class_id, name, method, color, prompts, pixels, percent)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (run_id, m["id"], m["name"], m["method"], m["color"],
                 m["prompts"], m["pixels"], m["percent"]),
            )

        self.conn.commit()
        return run_id

    # ---------------------------------------------------------------- blocks
    def add_blocks(self, run_id: int, blocks: list[dict[str, Any]]) -> None:
        """Grava os blocos do run e suas metricas por classe."""
        for blk in blocks:
            self.conn.execute(
                """INSERT INTO run_blocks
                   (run_id, block_index, row, col, x0, y0, x1, y1,
                    rgb_path, overlay_path, valid_px, total_px, classified_px)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (run_id, blk["block_index"], blk["row"], blk["col"],
                 blk["x0"], blk["y0"], blk["x1"], blk["y1"],
                 blk["rgb_path"], blk["overlay_path"],
                 blk["valid_px"], blk["total_px"], blk["classified_px"]),
            )
            for cid, px in blk["class_pixels"].items():
                self.conn.execute(
                    """INSERT INTO run_block_classes
                       (run_id, block_index, class_id, pixels) VALUES (?,?,?,?)""",
                    (run_id, blk["block_index"], int(cid), int(px)),
                )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
