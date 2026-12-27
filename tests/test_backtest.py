"""Contabilidad, costos y neutralidad de duración."""
import numpy as np
import pandas as pd
import pytest

from src import backtest as bt


def test_neto_nunca_supera_al_bruto_y_el_costo_cierra(result):
    for r in result.results.values():
        g, n5, n10 = (r.returns[c] for c in bt.COSTS)
        assert (n5 <= g + 1e-15).all() and (n10 <= n5 + 1e-15).all()
        assert np.allclose((1 + n5) / (1 + g), 1 - r.turnover * 5e-4, atol=1e-14)
        idle = r.turnover == 0
        assert idle.any() and np.array_equal(g[idle], n10[idle])


def test_neutralidad_de_duracion_en_cada_rebalanceo(result, snaps):
    assert np.allclose(result.log["md_cer"], result.log["md_fixed"], atol=1e-5)
    assert np.allclose(result.log["md_portfolio"], result.log["target"], atol=1e-5)
    # y recalculada desde las operaciones, no desde lo que informa el optimizador
    tr = result.results["tactica"].trades
    last = tr[tr["signal_date"] == tr["signal_date"].max()]
    tab = snaps[last["signal_date"].iloc[0]].table
    held = last[last["weight_after"] > 0].set_index("ticker")["weight_after"]
    if held.sum() > 0.999:
        assert float(held @ tab.loc[held.index, "md"]) == pytest.approx(last["target_md"].iloc[0], abs=1e-4)


def test_pesos_validos(result):
    tr = result.results["tactica"].trades
    assert (tr["weight_after"] >= 0).all() and (tr["weight_after"] <= 1).all()
    assert np.allclose(tr.groupby("exec_date")["delta"].sum().iloc[1:], 0, atol=1e-9)
    assert tr[tr.exec_date == tr.exec_date.min()]["delta"].sum() == pytest.approx(1)


def test_no_se_opera_un_papel_vencido(md, result):
    tr = result.results["tactica"].trades
    mat = md.instruments.loc[tr["ticker"], "maturity"].to_numpy()
    assert (mat > pd.to_datetime(tr["exec_date"]).to_numpy()).all()


def test_simulador_contra_cuenta_hecha_a_mano():
    d = pd.date_range("2026-01-05", periods=4, freq="B")
    px = pd.DataFrame({"A": [100, 110, 110, 121.0], "B": [100, 100, 90, 90.0]}, index=d)
    pan = bt.Panels(px, px.pct_change().fillna(0), px * 0.0)
    meta = dict(signal_date=d[0])
    plan = {d[0]: (pd.Series({"A": .5, "B": .5}), meta), d[2]: (pd.Series({"A": 1.0}), meta)}
    r = bt.simulate("x", plan, pan, d[0], d[-1])
    assert np.allclose(r.returns[0], [0, 0.05, (55 + 45) / 105 - 1, 0.10])
    assert np.allclose(r.turnover, [1, 0, 0.45 + 0.45, 0])
    assert r.returns[10].iloc[0] == pytest.approx(-0.001)


def test_canasta_minimiza_desvio_y_clava_duracion():
    w = bt.basket(pd.Series([1, 1, 1.0], ["a", "b", "c"]), pd.Series([.1, .4, .9], ["a", "b", "c"]), 0.4)
    assert w.sum() == pytest.approx(1) and w @ [.1, .4, .9] == pytest.approx(0.4) and (w >= 0).all()


def test_carry_mas_precio_explican_el_retorno(result):
    m = result.metrics["tactica"]
    assert (1 + m["carry_acumulado"]) * (1 + m["precio_acumulado"]) == pytest.approx(1 + m["bruto"]["total_return"])
