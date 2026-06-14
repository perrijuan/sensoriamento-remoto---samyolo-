#!/usr/bin/env python3
"""
run.py
======
Ponto de entrada (CLI) do pipeline de sensoriamento remoto SAM 3.1 + YOLO.

Uso basico:
    python run.py                       # usa config.yaml ao lado deste arquivo
    python run.py -c outro_config.yaml  # usa outra configuracao
    python run.py --input img.tif --output-dir saida_teste

As flags de linha de comando SOBRESCREVEM o que estiver no YAML, util para
testes rapidos sem editar o arquivo.

Exemplos:
    # Classificar a composicao Landsat ja existente:
    python run.py --input "../AULA 07.05/imagem final/Composite_Clip.tif"

    # Forcar CPU (se a GPU nao estiver disponivel) e tiles menores:
    python run.py --device cpu --tile-size 512
"""

from __future__ import annotations

import argparse
import os
import sys

# garante que o pacote 'src' seja importavel rodando de qualquer lugar
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config          # noqa: E402
from src.pipeline import run           # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Sensoriamento remoto (segmentacao) com SAM 3.1 + YOLO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument("-c", "--config", default=os.path.join(here, "config.yaml"),
                   help="Caminho do arquivo de configuracao YAML.")
    # overrides opcionais
    p.add_argument("--input", help="GeoTIFF de entrada (sobrescreve o YAML).")
    p.add_argument("--output-dir", help="Pasta de saida (sobrescreve o YAML).")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"],
                   help="Dispositivo de execucao.")
    p.add_argument("--tile-size", type=int, help="Tamanho do tile em pixels.")
    p.add_argument("--no-yolo", action="store_true",
                   help="Desativa o YOLO (classes hybrid/yolo viram apenas texto).")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not os.path.exists(args.config):
        print(f"ERRO: config nao encontrado: {args.config}", file=sys.stderr)
        return 2

    cfg = Config.load(args.config)

    # aplica overrides da linha de comando
    if args.input:
        cfg.input = args.input
    if args.output_dir:
        cfg.output_dir = cfg._abs(args.output_dir)
    if args.device:
        from src.config import _resolve_device
        cfg.device = _resolve_device(args.device)
    if args.tile_size:
        cfg.tile_size = args.tile_size
    if args.no_yolo:
        cfg.yolo_enabled = False

    try:
        run(cfg)
    except FileNotFoundError as e:
        print(f"\nERRO de arquivo: {e}", file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"\nFALHA: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
