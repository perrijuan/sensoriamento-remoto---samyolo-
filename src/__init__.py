"""
Pacote do pipeline de sensoriamento remoto SAM 3.1 + YOLO.

Modulos:
    config      -> carga e validacao do config.yaml
    raster      -> leitura de TIFF/bandas, normalizacao, tiling e escrita GeoTIFF
    sam3_backend-> wrapper do SAM 3.1 (segmentacao por texto/box)
    yolo_backend-> wrapper do YOLO (deteccao -> caixas para prompt)
    pipeline    -> orquestracao ponta-a-ponta
    visualize   -> paleta de cores e overlays
"""
