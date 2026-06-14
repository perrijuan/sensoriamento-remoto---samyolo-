"""
notebook.py
===========
Gera um notebook marimo (`comparar.py`) que le o banco SQLite de experimentos e
permite, de forma INTERATIVA:

  * escolher uma execucao (run) no menu;
  * ver os parametros usados, as bandas (R/G/B) e as metricas por classe;
  * escolher um bloco e comparar lado a lado o recorte RGB x overlay de classes.

O notebook e estatico (sempre o mesmo arquivo), mas le o banco em tempo real:
basta rodar `python run.py` mais vezes que novas execucoes aparecem no menu.

Abrir com:
    marimo edit saida/comparar.py      # editar/explorar
    marimo run  saida/comparar.py      # so visualizar (app)
"""

from __future__ import annotations

import os

# Template do notebook. NAO e uma f-string do Python: as chaves {} pertencem ao
# codigo gerado. O unico ponto substituido e o marcador __DB_PATH__.
_TEMPLATE = '''import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import sqlite3
    return mo, sqlite3


@app.cell
def _(mo):
    mo.md(
        """
        # Comparacao de execucoes — SAM 3.1 + YOLO

        Escolha uma execucao e um bloco para comparar o recorte **RGB** com o
        **overlay** das classes. Os parametros, as bandas e as metricas vem do
        banco SQLite gerado pelo pipeline.
        """
    )
    return


@app.cell
def _(sqlite3):
    DB_PATH = r"__DB_PATH__"

    def query(sql, params=()):
        con = sqlite3.connect(DB_PATH)
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()
    return DB_PATH, query


@app.cell
def _(mo, query):
    _runs = query(
        "SELECT run_id, timestamp, tile_size, sam_conf FROM runs ORDER BY run_id DESC"
    )
    _options = {
        f"run {r['run_id']} - {r['timestamp']} (tile {r['tile_size']}, conf {r['sam_conf']})": r["run_id"]
        for r in _runs
    }
    run_dd = mo.ui.dropdown(
        options=_options,
        value=(next(iter(_options)) if _options else None),
        label="Execucao (run)",
    )
    run_dd
    return (run_dd,)


@app.cell
def _(mo, query, run_dd):
    rid = run_dd.value
    if rid is None:
        _out = mo.md("**Banco vazio.** Rode `python run.py` para gerar uma execucao.")
    else:
        _p = query("SELECT * FROM runs WHERE run_id=?", (rid,))[0]
        _bands = query("SELECT channel, band_index FROM run_bands WHERE run_id=?", (rid,))
        _classes = query(
            "SELECT class_id, name, method, pixels, percent, prompts "
            "FROM run_classes WHERE run_id=? ORDER BY class_id",
            (rid,),
        )
        _band_str = ", ".join(f"{b['channel']}=B{b['band_index']}" for b in _bands)
        _out = mo.vstack([
            mo.md(f"### Parametros do run {rid}"),
            mo.md(
                f"- Entrada: `{_p['input_path']}`\\n"
                f"- Bandas: **{_band_str}**  |  stretch {_p['stretch_lo']}/{_p['stretch_hi']}\\n"
                f"- Tiling: {_p['tile_size']}px (overlap {_p['overlap']}, {_p['n_tiles']} tiles)\\n"
                f"- SAM: `{_p['sam_weights']}` conf {_p['sam_conf']}  |  "
                f"YOLO: {'on' if _p['yolo_enabled'] else 'off'} `{_p['yolo_weights']}`  |  "
                f"device {_p['device']}\\n"
                f"- Pos: min_area {_p['min_area_px']}, morph_close {_p['morph_close']}\\n"
                f"- **Classificado: {_p['classified_pct']:.2f}%** "
                f"({_p['width']}x{_p['height']} px, {_p['band_count']} bandas)"
            ),
            mo.md("### Metricas por classe"),
            mo.ui.table(_classes, selection=None),
        ])
    _out
    return (rid,)


@app.cell
def _(mo, query, rid):
    if rid is None:
        block_dd = mo.ui.dropdown(options={}, label="Bloco")
    else:
        _blks = query(
            "SELECT block_index, row, col, classified_px, total_px "
            "FROM run_blocks WHERE run_id=? ORDER BY block_index",
            (rid,),
        )
        _opts = {
            f"bloco [{b['row']},{b['col']}] - "
            f"{(100.0 * b['classified_px'] / b['total_px']) if b['total_px'] else 0:.1f}% classif.": b["block_index"]
            for b in _blks
        }
        block_dd = mo.ui.dropdown(
            options=_opts,
            value=(next(iter(_opts)) if _opts else None),
            label="Bloco para comparar",
        )
    block_dd
    return (block_dd,)


@app.cell
def _(block_dd, mo, query, rid):
    _bidx = block_dd.value
    if rid is None or _bidx is None:
        _comp = mo.md("Selecione uma execucao e um bloco.")
    else:
        _b = query(
            "SELECT * FROM run_blocks WHERE run_id=? AND block_index=?", (rid, _bidx)
        )[0]
        _bc = query(
            "SELECT c.name AS classe, bc.pixels "
            "FROM run_block_classes bc "
            "JOIN run_classes c ON c.run_id=bc.run_id AND c.class_id=bc.class_id "
            "WHERE bc.run_id=? AND bc.block_index=? ORDER BY bc.pixels DESC",
            (rid, _bidx),
        )
        _comp = mo.vstack([
            mo.hstack([
                mo.vstack([mo.md("**RGB (entrada)**"), mo.image(_b["rgb_path"])]),
                mo.vstack([mo.md("**Overlay (classes)**"), mo.image(_b["overlay_path"])]),
            ], justify="start", gap=2),
            mo.md(
                f"Bloco [{_b['row']},{_b['col']}] - colunas {_b['x0']}..{_b['x1']}, "
                f"linhas {_b['y0']}..{_b['y1']} - "
                f"{_b['classified_px']}/{_b['total_px']} px classificados"
            ),
            mo.ui.table(_bc, selection=None),
        ])
    _comp
    return


@app.cell
def _(mo):
    mo.md(
        """
        ---
        ## Comparar DUAS execucoes lado a lado

        Escolha duas execucoes (A e B) e um bloco na MESMA posicao para ver os
        dois overlays e as metricas por classe um ao lado do outro. Util para
        comparar bandas/prompts/tiling diferentes sobre a mesma area.
        """
    )
    return


@app.cell
def _(mo, query):
    _runs = query("SELECT run_id, timestamp FROM runs ORDER BY run_id DESC")
    _opts = {f"run {r['run_id']} - {r['timestamp']}": r["run_id"] for r in _runs}
    _keys = list(_opts)
    run_a = mo.ui.dropdown(
        options=_opts, value=(_keys[0] if _keys else None), label="Execucao A"
    )
    run_b = mo.ui.dropdown(
        options=_opts,
        value=(_keys[1] if len(_keys) > 1 else (_keys[0] if _keys else None)),
        label="Execucao B",
    )
    mo.hstack([run_a, run_b], justify="start", gap=2)
    return run_a, run_b


@app.cell
def _(mo, query, run_a):
    _rid = run_a.value
    if _rid is None:
        cmp_block = mo.ui.dropdown(options={}, label="Bloco")
    else:
        _blks = query(
            "SELECT block_index, row, col FROM run_blocks WHERE run_id=? "
            "ORDER BY block_index",
            (_rid,),
        )
        _opts = {f"bloco [{b['row']},{b['col']}]": b["block_index"] for b in _blks}
        cmp_block = mo.ui.dropdown(
            options=_opts,
            value=(next(iter(_opts)) if _opts else None),
            label="Bloco (mesma posicao nos dois runs)",
        )
    cmp_block
    return (cmp_block,)


@app.cell
def _(cmp_block, mo, query, run_a, run_b):
    _a, _b, _bi = run_a.value, run_b.value, cmp_block.value

    def _panel(rid, bi):
        _rows = query(
            "SELECT * FROM run_blocks WHERE run_id=? AND block_index=?", (rid, bi)
        )
        if not _rows:
            return mo.md(f"**run {rid}**: bloco {bi} inexistente neste run.")
        _blk = _rows[0]
        _bc = query(
            "SELECT c.name AS classe, bc.pixels "
            "FROM run_block_classes bc "
            "JOIN run_classes c ON c.run_id=bc.run_id AND c.class_id=bc.class_id "
            "WHERE bc.run_id=? AND bc.block_index=? ORDER BY bc.pixels DESC",
            (rid, bi),
        )
        _pct = (100.0 * _blk["classified_px"] / _blk["total_px"]) if _blk["total_px"] else 0
        return mo.vstack([
            mo.md(f"**run {rid}** - {_pct:.1f}% classificado"),
            mo.image(_blk["overlay_path"]),
            mo.ui.table(_bc, selection=None),
        ])

    if _a is None or _b is None or _bi is None:
        _out = mo.md("Selecione duas execucoes e um bloco.")
    else:
        _out = mo.hstack([_panel(_a, _bi), _panel(_b, _bi)], justify="start", gap=2)
    _out
    return


if __name__ == "__main__":
    app.run()
'''


def generate(notebook_path: str, db_path: str) -> str:
    """Escreve o notebook marimo apontando para `db_path`. Retorna o caminho."""
    os.makedirs(os.path.dirname(os.path.abspath(notebook_path)) or ".", exist_ok=True)
    content = _TEMPLATE.replace("__DB_PATH__", os.path.abspath(db_path))
    with open(notebook_path, "w", encoding="utf-8") as f:
        f.write(content)
    return notebook_path
