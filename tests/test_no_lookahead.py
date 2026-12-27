"""Ausencia de fuga: nada de lo decidido en t puede depender de algo publicado en t o después."""
import numpy as np
import pandas as pd
import pytest

from src import backtest as bt
from src import curves_breakeven as cb
from src import data_loader as dl
from src import macro_surprises as ms
from src.conventions import cer_window

T = pd.Timestamp


@pytest.mark.parametrize("ind,ref,day", [("IPC", "2026-10", "2026-11-12"), ("REM", "2026-10", "2026-11-05"),
                                         ("IPC", "2025-02", "2025-03-14"), ("REM", "2025-02", "2025-03-10")])
def test_el_dato_no_existe_hasta_la_rueda_siguiente(md, ind, ref, day):
    p, rel = pd.Period(ref, "M"), md.releases
    assert rel.is_official(ind, p) and rel.release_date(ind, p) == T(day)
    assert rel.latest_available(ind, T(ref + "-28")) < p              # durante el mes de referencia
    assert rel.latest_available(ind, T(day)) == p - 1                 # el mismo día de la publicación
    assert rel.latest_available(ind, md.calendar.add_bd(day, 1)) == p  # recién en la rueda siguiente


def test_todas_las_publicaciones_de_la_muestra_son_oficiales(md):
    a, b = md.prices.index[0].to_period("M") - 1, md.prices.index[-1].to_period("M") - 1
    for ind in ("IPC", "REM"):
        for p in pd.period_range(a, b, freq="M"):
            assert md.releases.is_official(ind, p), (ind, p)


def test_cada_rueda_usa_solo_lo_ya_publicado(md, hist, snaps):
    for t, r in hist.iterrows():
        assert md.releases.release_date("REM", pd.Period(r["rem_survey"], "M")) < t
        last = pd.Period(r["first_month"], "M") - 1
        assert md.releases.release_date("IPC", last) < t
        assert snaps[t].cer_known == cer_window(last)[1]


def test_borrar_el_futuro_no_cambia_el_pasado(md, snaps, hist):
    """Prueba de punta a punta: se elimina todo lo posterior a t y se recalcula."""
    for t in hist.index[[45, 120, 190, 260, 330, 400, 460]]:
        cut = md.truncated(t)
        assert cut.prices.index[-1] == t
        s = cb.snapshot(cut, t)
        assert np.allclose(s.nodes["breakeven_pct"].astype(float), snaps[t].nodes["breakeven_pct"].astype(float), atol=1e-10)
        g = ms.gap_history(cut, {t: s})
        assert g["gap"].iloc[0] == pytest.approx(hist.loc[t, "gap"], abs=1e-10)
        a, b = ms.fan(cut, t, s.first_month, 6, n=500), ms.fan(md, t, s.first_month, 6, n=500)
        assert np.array_equal(a.paths, b.paths)


def test_scores_y_posiciones_son_causales(hist):
    raw = ["gap", "slope"]
    full, pos = hist, bt.positions(hist)
    for k in (80, 200, 350):
        part = ms.add_scores(hist[raw].iloc[:k])
        for c in ("z", "dslope_z"):
            pd.testing.assert_series_equal(part[c], full[c].iloc[:k], check_exact=False, atol=1e-10)
        pd.testing.assert_series_equal(bt.positions(part), pos.iloc[:k])


def test_alterar_precios_futuros_no_toca_el_resultado_previo(md, snaps, hist, result):
    cut = hist.index[300]
    prices = md.prices.copy()
    prices.loc[prices.index > cut] *= 1.5
    fake = dl.MarketData(**{**md.__dict__, "prices": prices})
    r = bt.run(fake, snaps, hist, extras=False)
    a, b = r.results["tactica"].returns.loc[:cut], result.results["tactica"].returns.loc[:cut]
    pd.testing.assert_frame_equal(a, b)
    assert not np.allclose(r.results["tactica"].returns.loc[cut:], result.results["tactica"].returns.loc[cut:])


def test_se_ejecuta_despues_de_la_senal(result):
    tr = result.results["tactica"].trades
    assert (pd.to_datetime(tr["exec_date"]) > pd.to_datetime(tr["signal_date"])).all()


def test_el_calendario_errado_si_mira_el_futuro(md):
    """Control positivo: la versión con mes de referencia debe quedar en evidencia."""
    bad = bt.ReferenceMonthCalendar(pd.read_csv(dl.REF / "release_calendar.csv"), md.calendar)
    t, p = T("2026-10-20"), pd.Period("2026-10", "M")
    assert bad.latest_available("IPC", t) == p and bad.release_date("IPC", p) > t
