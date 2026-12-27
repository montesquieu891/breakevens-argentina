"""Procedencia de los datos y control automático de la lámina."""
import json

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src import data_loader as dl
from src import pipeline
from src import render_sheet as rs


def test_sin_cache_falla_en_vez_de_inventar(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "CACHE", tmp_path)
    monkeypatch.setattr(dl, "ROOT", tmp_path)
    with pytest.raises(dl.DataUnavailable):
        dl.load("cache")


def test_un_feed_caido_queda_asentado_y_no_borra_historia(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "CACHE", tmp_path)
    pd.DataFrame({"date": ["2026-01-05"], "value": [1.0]}).to_csv(tmp_path / "cer.csv", index=False)

    def down(*a, **k):
        raise dl.DataUnavailable("sin red")
    monkeypatch.setattr(dl, "_get", down)
    st = dl.refresh_cache()
    assert all(not f["ok"] and "sin red" in f["error"] for f in st["feeds"].values())
    assert len(pd.read_csv(tmp_path / "cer.csv")) == 1


def test_el_cache_es_acumulativo(tmp_path, monkeypatch):
    monkeypatch.setattr(dl, "CACHE", tmp_path)
    dl._merge("cer", pd.DataFrame({"date": ["2024-01-02", "2024-01-03"], "value": [1.0, 2.0]}))
    dl._merge("cer", pd.DataFrame({"date": ["2024-01-03", "2024-01-04"], "value": [2.5, 3.0]}))
    got = pd.read_csv(tmp_path / "cer.csv")
    assert got["date"].tolist() == ["2024-01-02", "2024-01-03", "2024-01-04"] and got["value"].tolist() == [1.0, 2.5, 3.0]


def test_modo_sintetico_marcado_y_lamina_sin_solapes(tmp_path):
    """Recorre todo el pipeline con otro mercado: los controles de colisión no dependen de los datos de hoy."""
    s = pipeline.run("synthetic", tmp_path)
    assert s["synthetic"] and s["data_mode"] == "synthetic"
    assert s["layout_audit"]["issues"] == []
    assert "SINTÉTICOS" in (tmp_path / "index.html").read_text()
    for f in ("sheet.png", "sheet.svg", "summary.json", "breakevens.csv", "trades.csv"):
        assert (tmp_path / f).stat().st_size > 500


def test_salidas_versionadas():
    s = json.loads((pipeline.OUT / "summary.json").read_text())
    assert not s["synthetic"] and s["layout_audit"]["issues"] == []
    assert {"cambio_de_regimen", "intervencion_primaria", "reinversion", "rezago_cer"} <= set(s["risks"])
    img = plt.imread(pipeline.OUT / "sheet.png")
    assert img.shape[:2] == (round(300 * rs.HEIGHT), round(300 * rs.WIDTH))


def test_auditoria_detecta_solape_recorte_y_bajo_contraste():
    fig = plt.figure(figsize=(4, 3))
    fig.text(.3, .5, "uno uno uno", color="white")
    fig.text(.32, .51, "dos dos dos", color="white")
    fig.text(.95, .1, "se sale del borde", color="white")
    fig.text(.1, .9, "gris", color="#30383e")
    txt = " | ".join(rs.audit(fig)["issues"])
    plt.close(fig)
    assert "solape" in txt and "recorte" in txt and "contraste" in txt


def test_paleta_legible():
    for c in (rs.INK, rs.INK2, rs.INK3, rs.REMC, rs.CYAN_T, rs.CORAL_T):
        assert rs.contrast(c, rs.BG) >= 4.5


def test_spread_separa_y_conserva_orden():
    y = rs.spread([10.0, 10.5, 11.0, 40.0], 5)
    assert y == sorted(y) and min(b - a for a, b in zip(y, y[1:])) >= 5 - 1e-9 and y[3] == 40.0
