#!/usr/bin/env bash
# =============================================================================
# setup_env.sh -- prepara o ambiente para o pipeline SAM 3.1 + YOLO
# =============================================================================
# Cria um ambiente virtual, instala o PyTorch CUDA correto e as dependencias.
# Rode:  bash setup_env.sh
# =============================================================================
set -e

echo ">> Criando ambiente virtual .venv (Python 3.12)"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">> Atualizando pip"
pip install --upgrade pip

echo ">> Instalando PyTorch com CUDA 12.8 (para sua GPU de 7 GB)"
# Se NAO tiver GPU/driver, troque a linha abaixo por:  pip install torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo ">> Instalando as demais dependencias"
pip install -r requirements.txt

echo ""
echo ">> Pronto. Faltam os PESOS dos modelos:"
echo "   1) SAM 3.1: solicite acesso em https://huggingface.co/facebook/sam3"
echo "      depois rode:  huggingface-cli login"
echo "      e baixe o checkpoint (sam3.pt) para esta pasta."
echo "   2) YOLO:    yolo11n.pt baixa automaticamente no primeiro uso."
echo ""
echo ">> Para rodar:  source .venv/bin/activate && python run.py"
