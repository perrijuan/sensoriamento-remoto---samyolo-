"""
raster.py
=========
Camada de geoprocessamento do pipeline. Responsavel por:

  1. Ler um GeoTIFF multibanda OU empilhar varias bandas .tif em um unico cubo.
  2. Selecionar 3 bandas e normaliza-las para uma imagem RGB de 8 bits (o formato
     que SAM 3 e YOLO esperam), usando esticamento por percentis.
  3. Gerar janelas (tiles) com sobreposicao para processar imagens grandes sem
     estourar a VRAM.
  4. Escrever o resultado (raster de classificacao) preservando CRS/transform,
     e opcionalmente vetorizar em GeoJSON.

Tudo depende de `rasterio` (que embute o GDAL). A georreferencia (CRS + affine
transform) e propagada da entrada para todas as saidas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.io import MemoryFile


# ---------------------------------------------------------------------------
# Estruturas de dados
# ---------------------------------------------------------------------------
@dataclass
class RasterSource:
    """Imagem de entrada ja aberta + metadados geoespaciais.

    Atributos:
        data      -> cubo (bandas, H, W) com os dados crus (dtype original)
        profile   -> profile do rasterio (CRS, transform, dtype, etc.)
        nodata    -> valor nodata (ou None)
    """
    data: np.ndarray            # shape (bands, H, W)
    profile: dict
    nodata: float | None

    @property
    def height(self) -> int:
        return self.data.shape[1]

    @property
    def width(self) -> int:
        return self.data.shape[2]

    @property
    def band_count(self) -> int:
        return self.data.shape[0]


@dataclass
class Tile:
    """Um recorte (janela) da imagem ja em RGB uint8, pronto para o modelo."""
    rgb: np.ndarray             # (h, w, 3) uint8
    valid: np.ndarray           # (h, w) bool  -> pixels validos (nao-nodata)
    row_off: int                # deslocamento na imagem completa
    col_off: int


# ---------------------------------------------------------------------------
# Leitura / empilhamento de bandas
# ---------------------------------------------------------------------------
def load_source(input_path: str | None, band_files: list[str]) -> RasterSource:
    """Carrega a imagem de entrada.

    Se `band_files` for nao-vazio, empilha cada arquivo como uma banda (todos
    precisam ter a mesma grade). Caso contrario, le `input_path` diretamente.
    """
    if band_files:
        return _stack_band_files(band_files)
    if not input_path:
        raise ValueError("Nenhuma entrada fornecida (input_path/band_files vazios).")
    with rasterio.open(input_path) as ds:
        data = ds.read()  # (bands, H, W)
        profile = ds.profile.copy()
        nodata = ds.nodata
    return RasterSource(data=data, profile=profile, nodata=nodata)


def _stack_band_files(paths: list[str]) -> RasterSource:
    """Empilha varios .tif de banda unica num cubo (bands, H, W)."""
    arrays = []
    profile = None
    nodata = None
    for i, p in enumerate(paths):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Banda nao encontrada: {p}")
        with rasterio.open(p) as ds:
            arr = ds.read(1)  # primeira banda de cada arquivo
            if profile is None:
                profile = ds.profile.copy()
                nodata = ds.nodata
            elif (ds.width, ds.height) != (profile["width"], profile["height"]):
                raise ValueError(
                    f"Banda {p} tem grade diferente da primeira; reamostre antes."
                )
            arrays.append(arr)
    cube = np.stack(arrays, axis=0)
    profile["count"] = cube.shape[0]
    return RasterSource(data=cube, profile=profile, nodata=nodata)


# ---------------------------------------------------------------------------
# Normalizacao -> RGB uint8
# ---------------------------------------------------------------------------
def to_rgb8(
    src: RasterSource,
    rgb_bands: list[int],
    percentiles: tuple[float, float] = (2, 98),
    respect_nodata: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Converte o cubo de bandas numa imagem RGB de 8 bits.

    Para cada banda escolhida, aplica esticamento linear entre os percentis
    informados (robusto a outliers), mapeando para 0..255.

    Retorna:
        rgb   -> (H, W, 3) uint8
        valid -> (H, W) bool  (True onde o pixel NAO e nodata)
    """
    bands = src.data
    H, W = src.height, src.width

    # Mascara de validade (pixels nodata sao ignorados na estatistica e na saida)
    valid = np.ones((H, W), dtype=bool)
    if respect_nodata and src.nodata is not None:
        # um pixel e invalido se QUALQUER banda usada for nodata
        for b in rgb_bands:
            valid &= bands[b - 1] != src.nodata

    out = np.zeros((H, W, 3), dtype=np.uint8)
    plo, phi = percentiles
    for ch, b in enumerate(rgb_bands):
        if b < 1 or b > src.band_count:
            raise ValueError(
                f"Banda RGB {b} fora do intervalo 1..{src.band_count}."
            )
        band = bands[b - 1].astype(np.float32)
        sample = band[valid] if valid.any() else band.ravel()
        lo, hi = np.percentile(sample, [plo, phi])
        if hi <= lo:
            hi = lo + 1.0
        scaled = np.clip((band - lo) / (hi - lo), 0, 1) * 255.0
        out[..., ch] = scaled.astype(np.uint8)

    out[~valid] = 0  # nodata -> preto
    return out, valid


# ---------------------------------------------------------------------------
# Tiling (janelamento com sobreposicao)
# ---------------------------------------------------------------------------
def iter_tiles(
    rgb: np.ndarray,
    valid: np.ndarray,
    tile_size: int,
    overlap: int,
    skip_empty: bool = True,
) -> Iterator[Tile]:
    """Itera tiles (h x w) cobrindo a imagem com `overlap` pixels de sobreposicao.

    A sobreposicao reduz artefatos de costura: a fusao posterior (por confianca)
    cuida das regioes onde tiles vizinhos se cruzam.
    """
    H, W = rgb.shape[:2]
    step = max(1, tile_size - overlap)
    rows = list(range(0, max(1, H - overlap), step))
    cols = list(range(0, max(1, W - overlap), step))
    for r in rows:
        for c in cols:
            r0, c0 = r, c
            r1, c1 = min(r0 + tile_size, H), min(c0 + tile_size, W)
            tile_rgb = rgb[r0:r1, c0:c1]
            tile_valid = valid[r0:r1, c0:c1]
            if skip_empty and not tile_valid.any():
                continue  # tile totalmente nodata -> pula
            yield Tile(rgb=tile_rgb, valid=tile_valid, row_off=r0, col_off=c0)


# ---------------------------------------------------------------------------
# Escrita de saida (GeoTIFF e vetor)
# ---------------------------------------------------------------------------
def write_label_geotiff(
    path: str,
    label: np.ndarray,
    src: RasterSource,
    colormap: dict[int, tuple[int, int, int]] | None = None,
) -> None:
    """Escreve o raster de classificacao (uint8, 1 banda) georreferenciado.

    `label`    -> (H, W) uint8, valor = id da classe (0 = fundo)
    `colormap` -> opcional, paleta {id: (r,g,b)} embutida no GeoTIFF para que
                  visualizadores (QGIS) mostrem as cores automaticamente.
    """
    profile = src.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=0, compress="lzw")
    # remove chaves que podem conflitar com count=1
    profile.pop("photometric", None)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(label.astype(np.uint8), 1)
        if colormap:
            # rasterio espera {valor: (r,g,b,a)}
            cm = {k: (v[0], v[1], v[2], 255) for k, v in colormap.items()}
            cm[0] = (0, 0, 0, 0)  # fundo transparente
            dst.write_colormap(1, cm)


def write_binary_mask(path: str, mask: np.ndarray, src: RasterSource) -> None:
    """Salva uma mascara binaria (0/1) como GeoTIFF georreferenciado."""
    profile = src.profile.copy()
    profile.update(count=1, dtype="uint8", nodata=0, compress="lzw")
    profile.pop("photometric", None)
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype(np.uint8), 1)


def vectorize_label(
    path: str,
    label: np.ndarray,
    src: RasterSource,
    classes: dict[int, str],
) -> None:
    """Vetoriza o raster de classificacao em GeoJSON (poligonos por classe).

    Cada feature recebe propriedades {class_id, class_name}. As geometrias saem
    no CRS da imagem (mesmo transform), prontas para abrir no QGIS.
    """
    import json
    from rasterio.features import shapes

    transform = src.profile["transform"]
    crs = src.profile.get("crs")
    features = []
    for cid, cname in classes.items():
        mask = (label == cid).astype(np.uint8)
        if not mask.any():
            continue
        for geom, val in shapes(mask, mask=mask.astype(bool), transform=transform):
            features.append({
                "type": "Feature",
                "geometry": geom,
                "properties": {"class_id": int(cid), "class_name": cname},
            })
    fc = {
        "type": "FeatureCollection",
        "crs": ({"type": "name", "properties": {"name": str(crs)}} if crs else None),
        "features": features,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(fc, f)
