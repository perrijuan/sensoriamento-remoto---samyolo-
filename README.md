# Sensoriamento Remoto com SAM 3.1 + YOLO

Pipeline de **segmentação semântica de imagens de sensoriamento remoto** que
classifica as classes **mar, areia, árvores, ruas e prédios** a partir de um
**GeoTIFF multibanda** (ou de bandas soltas empilhadas), preservando a
georreferência (CRS + transform) na saída.

O motor de segmentação é o **SAM 3.1** (Meta, *Segment Anything Model 3.1*),
que segmenta por **conceito/texto** (open-vocabulary), reforçado pelo **YOLO**
como detector que gera *bounding boxes* para refinar instâncias. Tudo foi
projetado para rodar em **7 GB de VRAM**.

---

## 1. Por que esta arquitetura? (resumo da pesquisa)

| Decisão | Justificativa |
|---|---|
| **SAM 3.1 como motor principal** | O SAM 3 introduziu *promptable concept segmentation*: você dá uma frase ("sea", "trees") e ele segmenta **todas as instâncias** daquele conceito. É exatamente o que precisamos para as 5 classes, sem treinar nada. (848M parâmetros, detector + tracker com encoder compartilhado.) |
| **SAM 3.1 (e não 3.0)** | A release de 27/03/2026 (*Object Multiplex*) trouxe checkpoints melhores e **muito mais eficientes** — em FP16 o uso cai para a faixa de ~4–6 GB, o que viabiliza os seus 7 GB. |
| **FP16 (`half=True`)** | Reduz quase pela metade a VRAM e acelera a inferência, com perda de qualidade desprezível. **Essencial** aqui. |
| **Tiling com sobreposição** | Imagens de sensoriamento são enormes. Processamos em janelas de 1024px (com 128px de overlap) — a VRAM passa a depender do *tile*, não da imagem inteira. |
| **YOLO + SAM (box-prompt)** | Padrão consolidado na literatura (ex.: *YOLOSAM* para prédios, pipelines YOLO→SAM para SAR/UAV): o YOLO localiza rápido, o SAM refina a borda. Reduz custo e melhora instâncias (prédios/árvores). |
| **rasterio** | Lê/escreve GeoTIFF multibanda, janelas e CRS sem dor de cabeça (embute GDAL). |

> **Fontes da pesquisa:** [SAM 3 (repo oficial)](https://github.com/facebookresearch/sam3) ·
> [Release SAM 3.1](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md) ·
> [SAM 3 no Ultralytics](https://docs.ultralytics.com/models/sam-3/) ·
> [Deploy SAM 3 / VRAM (Spheron)](https://www.spheron.network/blog/deploy-sam-3-gpu-cloud/) ·
> [YOLOSAM — segmentação de prédios](https://www.researchgate.net/publication/399174152_YOLOSAM_A_YOLO-Guided_SAM_for_Accurate_Building_Segmentation_in_Remote_Sensing_Images) ·
> [Pipeline híbrido YOLO+SAM (UAV)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12609025/)

---

## 2. ⚠️ Aviso importante sobre a SUA imagem (Landsat 9)

Seus dados em `AULA 07.05/BANDAS/` são **Landsat 9 (resolução 30 m/pixel)**.
Nessa resolução:

- ✅ **mar, areia (praia/dunas) e vegetação** são bem segmentáveis.
- ❌ **ruas e prédios individuais NÃO são resolvíveis** — cada pixel cobre 30×30 m,
  maior que uma casa ou uma rua. O SAM não "inventa" o que o sensor não capturou.

**Para ruas/prédios reais** use imagem de **alta resolução** (drone, ou satélite
submétrico tipo WorldView/Pléiades/CBERS-4A PAN). O código funciona igual — basta
apontar o TIFF de alta resolução e ajustar `bands.rgb`.

---

## 3. Instalação

Requisitos: **Python ≥ 3.12**, **PyTorch ≥ 2.7 com CUDA ≥ 12.6**, GPU NVIDIA.

```bash
cd sam3_sensoriamento
bash setup_env.sh          # cria .venv, instala torch CUDA + dependências
source .venv/bin/activate
```

### Pesos dos modelos

1. **SAM 3.1** — acesso restrito no Hugging Face:
   - Solicite acesso em <https://huggingface.co/facebook/sam3>
   - `huggingface-cli login`
   - Baixe `sam3.pt` para a pasta do projeto (ou aponte o caminho em `config.yaml`).
2. **YOLO** — `yolo11n.pt` baixa automaticamente no primeiro uso. Para prédios/árvores
   reais, substitua por um YOLO **treinado em imagens aéreas/orbitais**.

---

## 4. Como usar

### 4.1 Configurar (`config.yaml`)
Edite o `config.yaml`. Os pontos mais importantes:

```yaml
io:
  input: "../AULA 07.05/imagem final/Composite_Clip.tif"   # seu TIFF
bands:
  rgb: [4, 3, 2]        # Landsat 9 cor natural = R:B4 G:B3 B:B2
classes:
  - {id: 1, name: "mar", method: "text", prompts: ["sea", "ocean water"], ...}
tiling:
  tile_size: 1024       # reduza se der "out of memory"
models:
  sam3: {weights: "sam3.pt", half: true}   # half=true é o que cabe em 7 GB
```

### 4.2 Empilhar bandas soltas (em vez de um composite)
No `config.yaml`, preencha `io.band_files` na ordem desejada — ex. Landsat 9 B1..B7
(já há um exemplo comentado no arquivo). O `bands.rgb` passa a indexar essa pilha.

### 4.3 Rodar

```bash
python run.py                              # usa config.yaml
python run.py --input outra.tif            # troca a entrada
python run.py --device cpu --tile-size 512 # sem GPU / tiles menores
python run.py --no-yolo                    # só SAM (texto)
```

---

## 5. Saídas (pasta `saida/`)

| Arquivo | Conteúdo |
|---|---|
| `classificacao.tif` | **Raster de classes** (1 banda uint8, id por pixel) georreferenciado, com paleta embutida — abre colorido no QGIS. |
| `classificacao.geojson` | **Polígonos vetoriais** por classe (`class_id`, `class_name`) no CRS da imagem. |
| `overlay.png` | Imagem RGB com as máscaras sobrepostas (inspeção rápida). |
| `mascara_<classe>.tif` | (opcional) Máscara binária por classe. |
| `relatorio.txt` | Área (px e %) ocupada por cada classe. |
| `experimentos.db` | **Banco SQLite** que acumula toda execução: parâmetros, bandas (R/G/B) e métricas (totais e por bloco). |
| `blocks/run_NNNN/` | A saída dividida em **blocos** (grade `comparacao.grid`): pares `*_rgb.png` × `*_overlay.png`. |
| `comparar.py` | **Notebook marimo** que lê o banco e compara runs/blocos lado a lado. |

Tabela de ids: `1=mar, 2=areia, 3=arvores, 4=ruas, 5=predios` (configurável).

### 5.1 Comparar execuções (blocos + banco + notebook marimo)

A cada `python run.py`, além das saídas acima, o pipeline:

1. **Divide a imagem em blocos** (grade `linhas × colunas` definida em
   `comparacao.grid`, padrão `8×8`) e salva, por bloco, o recorte **RGB** e o
   recorte **overlay** das classes — é o "antes/depois" para inspeção.
2. **Grava parâmetros, bandas usadas e métricas** (totais e por bloco) num banco
   **SQLite** (`saida/experimentos.db`) que **acumula** todas as execuções — assim
   dá para comparar experimentos com bandas/prompts/tiling diferentes.
3. **(Re)gera o notebook marimo** `saida/comparar.py`.

Abra o comparador interativo com:

```bash
marimo edit saida/comparar.py     # explorar/editar
marimo run  saida/comparar.py     # só visualizar (modo app)
```

O notebook tem duas formas de comparação:

- **Dentro de um run** — escolha a execução (vê parâmetros, bandas e métricas por
  classe) e um bloco (compara RGB × overlay lado a lado, com a contagem de pixels
  por classe naquele bloco).
- **Entre dois runs** — escolha as execuções **A** e **B** e um bloco na mesma
  posição para ver os dois overlays e as métricas por classe lado a lado (ideal
  para comparar bandas/prompts/tiling diferentes sobre a mesma área).

Configure tudo no bloco `comparacao:` do `config.yaml` (`enabled`, `grid`,
`db_path`, `notebook`, `overlay_alpha`).

---

## 6. Ajuste fino para 7 GB de VRAM

Se aparecer **`CUDA out of memory`**:

1. **Reduza o tile**: `tiling.tile_size: 768` → `512` (impacto direto na VRAM).
2. Garanta **`half: true`** em `models.sam3` e `models.yolo`.
3. Use YOLO **nano** (`yolo11n.pt`) ou desative o YOLO (`--no-yolo`).
4. Feche outras aplicações que usam a GPU.
5. Último recurso: `--device cpu` (funciona, porém lento).

O pipeline já chama `torch.cuda.empty_cache()` entre tiles e carrega os modelos
de forma preguiçosa (*lazy*), então o pico de memória é o de **um** tile.

---

## 7. Estrutura do projeto

```
sam3_sensoriamento/
├── README.md            # este arquivo
├── requirements.txt     # dependências
├── setup_env.sh         # script de instalação
├── config.yaml          # TODA a configuração (edite aqui)
├── run.py               # CLI / ponto de entrada
└── src/
    ├── config.py        # carga e validação do YAML
    ├── raster.py        # TIFF/bandas, normalização, tiling, escrita GeoTIFF/GeoJSON
    ├── sam3_backend.py  # wrapper do SAM 3.1 (texto + box prompt)
    ├── yolo_backend.py  # wrapper do YOLO (detecção -> caixas)
    ├── pipeline.py      # orquestração ponta-a-ponta + fusão multi-classe
    ├── visualize.py     # paleta de cores e overlay PNG
    ├── blocks.py        # divide a saída em blocos (recortes RGB × overlay)
    ├── database.py      # banco SQLite: parâmetros, bandas e métricas por run/bloco
    └── notebook.py      # gera o notebook marimo de comparação (comparar.py)
```

---

## 8. Como o método de cada classe é escolhido

No `config.yaml`, cada classe tem `method`:

- **`text`** — só prompt de texto do SAM 3.1. Ideal para classes "stuff"
  (mar, areia, ruas) que não têm contornos de instância bem definidos.
- **`yolo`** — YOLO detecta caixas → SAM segmenta dentro delas. Para instâncias
  bem definidas quando você tem um YOLO treinado.
- **`hybrid`** *(padrão p/ árvores e prédios)* — combina os dois: usa o texto do
  SAM **e** as caixas do YOLO, ficando com a máscara de maior confiança. Robusto
  mesmo quando o YOLO não conhece a classe (cai no texto).

A **fusão final** é por confiança: cada pixel recebe a classe de maior *score*
(e a sobreposição entre tiles é resolvida do mesmo jeito), evitando dupla
contagem.

---

## 9. Limitações conhecidas

- Os nomes de prompt do SAM 3 são em **inglês** (o modelo foi treinado assim) —
  por isso `prompts` usa termos como `"sea"`, `"trees"`. As classes/saídas
  continuam em português.
- A API do SAM 3 é nova; se algum nome de classe mudar na lib, ajuste **apenas**
  `src/sam3_backend.py` (há instruções e a alternativa do repo oficial no topo
  do arquivo).
- Qualidade depende fortemente da **resolução** da imagem (ver seção 2) e da
  escolha das bandas RGB.
