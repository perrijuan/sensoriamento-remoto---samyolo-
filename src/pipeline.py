"""
pipeline.py
===========
Orquestracao ponta-a-ponta do sensoriamento remoto.

Fluxo:
    1. Carrega a imagem (TIFF multibanda ou bandas empilhadas).
    2. Normaliza 3 bandas escolhidas -> RGB uint8 + mascara de validade.
    3. Percorre a imagem em TILES (janelas com sobreposicao).
    4. Para cada tile, e para cada CLASSE:
         - method "text"   -> SAM 3.1 com prompt de texto
         - method "yolo"   -> YOLO detecta caixas -> SAM 3.1 com box-prompt
         - method "hybrid" -> uniao (maximo) dos dois acima
       O resultado e um MAPA DE CONFIANCA (H, W) por classe naquele tile.
    5. FUSAO: cada pixel recebe a classe de MAIOR confianca (entre classes e
       entre tiles que se sobrepoem), respeitando o limiar de confianca do SAM.
    6. Pos-processamento (morfologia + remocao de manchas pequenas).
    7. Escrita: GeoTIFF de classificacao (+colormap), GeoJSON vetorial,
       overlay PNG e, opcionalmente, mascaras binarias por classe.

Toda a logica pesada de GPU acontece um tile por vez, em FP16, com
`empty_cache()` entre tiles -> e isso que mantem o uso dentro de 7 GB.
"""

from __future__ import annotations

import os

import numpy as np
from tqdm import tqdm

from .config import Config
from . import raster
from .sam3_backend import SAM3Segmenter
from .yolo_backend import YOLODetector
from . import visualize
from . import blocks as blocks_mod
from . import notebook as notebook_mod
from .database import ExperimentDB


def run(cfg: Config) -> dict[str, str]:
    """Executa o pipeline completo. Retorna um dict {nome_saida: caminho}."""
    os.makedirs(cfg.output_dir, exist_ok=True)

    # ----------------------------------------------------------------- 1) IO
    print("[1/6] Carregando imagem de entrada...")
    src = raster.load_source(cfg.input_path, cfg.band_file_paths)
    print(f"      dimensoes: {src.width} x {src.height}, bandas: {src.band_count}, "
          f"CRS: {src.profile.get('crs')}")

    # ----------------------------------------------------- 2) RGB + validade
    print(f"[2/6] Montando RGB a partir das bandas {cfg.rgb_bands} "
          f"(stretch {cfg.stretch_percentiles})...")
    rgb, valid = raster.to_rgb8(
        src, cfg.rgb_bands, cfg.stretch_percentiles, cfg.respect_nodata
    )

    # ------------------------------------------------------------ 3) modelos
    print(f"[3/6] Inicializando modelos (device={cfg.device}, "
          f"FP16={cfg.sam_half})...")
    sam = SAM3Segmenter(cfg.sam_weights, cfg.sam_conf, cfg.sam_half, cfg.device)

    yolo = None
    needs_yolo = cfg.yolo_enabled and any(
        c.method in ("yolo", "hybrid") for c in cfg.classes
    )
    if needs_yolo:
        yolo = YOLODetector(cfg.yolo_weights, cfg.yolo_conf, cfg.yolo_imgsz,
                            cfg.yolo_half, cfg.device)

    # Acumuladores globais (memoria leve: 2 arrays HxW, independente do nº de tiles)
    H, W = src.height, src.width
    best_score = np.zeros((H, W), dtype=np.float32)  # melhor confianca por pixel
    label = np.zeros((H, W), dtype=np.uint8)         # id de classe vencedor

    # ------------------------------------------------------------- 4-5) tiles
    tiles = list(raster.iter_tiles(
        rgb, valid, cfg.tile_size, cfg.overlap, cfg.skip_empty
    ))
    print(f"[4/6] Processando {len(tiles)} tiles de {cfg.tile_size}px "
          f"(overlap {cfg.overlap})...")

    for tile in tqdm(tiles, desc="tiles", unit="tile"):
        _process_tile(tile, cfg, sam, yolo, best_score, label)
        sam.free()  # devolve VRAM antes do proximo tile

    # ----------------------------------------------------- 6) pos-processamento
    print("[5/6] Pos-processamento (morfologia + remocao de ruido)...")
    label[~valid] = 0  # garante que nodata fique como fundo
    label = _postprocess(label, cfg)

    # ----------------------------------------------------------- 7) escrita
    print("[6/6] Salvando resultados...")
    outputs = _write_outputs(cfg, src, rgb, label)

    # ------------------- 8) blocos + banco SQLite + notebook marimo
    if cfg.compare_enabled:
        outputs.update(_record_experiment(cfg, src, rgb, label, valid, len(tiles)))

    print("Concluido. Arquivos gerados:")
    for k, v in outputs.items():
        print(f"   - {k}: {v}")
    return outputs


# ---------------------------------------------------------------------------
# Processamento de um tile
# ---------------------------------------------------------------------------
def _process_tile(tile, cfg: Config, sam: SAM3Segmenter, yolo,
                  best_score: np.ndarray, label: np.ndarray) -> None:
    """Segmenta um tile e funde o resultado nos acumuladores globais."""
    # Extrai as features do tile UMA vez; reutiliza para todos os prompts.
    sam.set_image(tile.rgb)

    r0, c0 = tile.row_off, tile.col_off
    h, w = tile.rgb.shape[:2]

    for cls in cfg.classes:
        conf = np.zeros((h, w), dtype=np.float32)

        # --- componente de TEXTO ---
        if cls.method in ("text", "hybrid") and cls.prompts:
            conf = np.maximum(conf, sam.segment_text(cls.prompts))

        # --- componente YOLO -> box-prompt ---
        if cls.method in ("yolo", "hybrid") and yolo is not None:
            boxes = yolo.detect(tile.rgb, cls.yolo_classes)
            if len(boxes) > 0:
                conf = np.maximum(conf, sam.segment_boxes(boxes))

        # aplica limiar de confianca e mascara de validade do tile
        conf[~tile.valid] = 0.0
        conf[conf < cfg.sam_conf] = 0.0
        if not conf.any():
            continue

        # FUSAO por confianca: o pixel troca de classe se este score for maior.
        region_best = best_score[r0:r0 + h, c0:c0 + w]
        region_label = label[r0:r0 + h, c0:c0 + w]
        win = conf > region_best
        region_best[win] = conf[win]
        region_label[win] = cls.id


# ---------------------------------------------------------------------------
# Pos-processamento
# ---------------------------------------------------------------------------
def _postprocess(label: np.ndarray, cfg: Config) -> np.ndarray:
    """Aplica fechamento morfologico e remove manchas menores que min_area_px."""
    import cv2

    out = label.copy()
    ids = [c.id for c in cfg.classes]

    for cid in ids:
        mask = (out == cid).astype(np.uint8)
        if not mask.any():
            continue

        # fechamento: preenche pequenos buracos e suaviza bordas
        if cfg.morph_close and cfg.morph_close > 0:
            k = np.ones((cfg.morph_close, cfg.morph_close), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        # remocao de componentes conexos pequenos (ruido sal-e-pimenta)
        if cfg.min_area_px and cfg.min_area_px > 0:
            n, lbl, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for comp in range(1, n):
                if stats[comp, cv2.CC_STAT_AREA] < cfg.min_area_px:
                    mask[lbl == comp] = 0

        # reescreve a classe processada (sem sobrepor outras: limpa antes)
        out[out == cid] = 0
        out[mask.astype(bool)] = cid
    return out


# ---------------------------------------------------------------------------
# Escrita das saidas
# ---------------------------------------------------------------------------
def _write_outputs(cfg: Config, src, rgb: np.ndarray, label: np.ndarray) -> dict[str, str]:
    out: dict[str, str] = {}
    colormap = {c.id: c.color for c in cfg.classes}
    names = {c.id: c.name for c in cfg.classes}
    od = cfg.output_dir

    # 1) Raster de classificacao georreferenciado (principal)
    tif = os.path.join(od, "classificacao.tif")
    raster.write_label_geotiff(tif, label, src, colormap)
    out["GeoTIFF classes"] = tif

    # 2) Vetor GeoJSON
    if cfg.vectorize:
        gj = os.path.join(od, "classificacao.geojson")
        raster.vectorize_label(gj, label, src, names)
        out["GeoJSON"] = gj

    # 3) Overlay PNG
    if cfg.save_overlay:
        png = os.path.join(od, "overlay.png")
        visualize.save_png(png, visualize.overlay(rgb, label, colormap, alpha=0.5))
        out["Overlay PNG"] = png

    # 4) Mascaras binarias por classe
    if cfg.save_per_class:
        for c in cfg.classes:
            p = os.path.join(od, f"mascara_{c.name}.tif")
            raster.write_binary_mask(p, (label == c.id), src)
            out[f"Mascara {c.name}"] = p

    # 5) Relatorio simples de areas (em pixels e %)
    rep = os.path.join(od, "relatorio.txt")
    _write_report(rep, label, cfg)
    out["Relatorio"] = rep
    return out


def _write_report(path: str, label: np.ndarray, cfg: Config) -> None:
    """Grava um resumo de quantos pixels/percentual cada classe ocupou."""
    total = int((label >= 0).size)
    classified = int((label > 0).sum())
    lines = ["Relatorio de classificacao (SAM 3.1 + YOLO)", "=" * 44, ""]
    for c in cfg.classes:
        px = int((label == c.id).sum())
        pct = 100.0 * px / total if total else 0.0
        lines.append(f"{c.name:>10} (id {c.id}): {px:>12} px  ({pct:5.2f}%)")
    lines.append("-" * 44)
    lines.append(f"{'classificado':>10}      : {classified:>12} px  "
                 f"({100.0*classified/total if total else 0:5.2f}%)")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Blocos + banco SQLite + notebook marimo
# ---------------------------------------------------------------------------
def _record_experiment(cfg: Config, src, rgb: np.ndarray, label: np.ndarray,
                       valid: np.ndarray, n_tiles: int) -> dict[str, str]:
    """Divide a saida em blocos, registra tudo no SQLite e (re)gera o notebook."""
    colormap = {c.id: tuple(c.color) for c in cfg.classes}
    total_px = int(label.size)
    classified_px = int((label > 0).sum())

    # metricas por classe (espelham o relatorio.txt, mas estruturadas p/ o banco)
    class_metrics = [
        {
            "id": c.id,
            "name": c.name,
            "method": c.method,
            "color": "{},{},{}".format(*c.color),
            "prompts": "; ".join(c.prompts),
            "pixels": int((label == c.id).sum()),
            "percent": 100.0 * int((label == c.id).sum()) / total_px if total_px else 0.0,
        }
        for c in cfg.classes
    ]

    db = ExperimentDB(cfg.db_path)
    try:
        run_id = db.start_run(cfg, src, class_metrics, n_tiles, total_px, classified_px)

        # blocos deste run -> saida/blocks/run_<id>/
        blocks_dir = os.path.join(cfg.output_dir, "blocks", f"run_{run_id:04d}")
        blocks_info = blocks_mod.export_blocks(
            rgb, label, valid, colormap, cfg.grid, blocks_dir, cfg.overlay_alpha
        )
        db.add_blocks(run_id, blocks_info)
    finally:
        db.close()

    notebook_mod.generate(cfg.notebook_path, cfg.db_path)

    print(f"      run #{run_id} registrado: {cfg.grid[0]}x{cfg.grid[1]} = "
          f"{len(blocks_info)} blocos")
    return {
        "Banco SQLite": cfg.db_path,
        "Blocos (PNG)": blocks_dir,
        "Notebook marimo": cfg.notebook_path,
    }
