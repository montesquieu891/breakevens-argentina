"""Valuación, CER y relación de Fisher."""
import numpy as np
import pandas as pd
import pytest

from src import curves_breakeven as cb
from src.conventions import cer_window, days_30_360

T = pd.Timestamp


def test_30_360():
    assert days_30_360(T("2025-01-31"), T("2027-01-15")) == 705
    assert days_30_360(T("2025-12-15"), T("2026-11-30")) == 345


def test_cer_reproduce_el_ipc_publicado(md):
    """El CER del 15 al 15 devenga exactamente el IPC de dos meses antes."""
    for ref in pd.period_range("2024-01", md.releases.latest_available("IPC", md.prices.index[-1]), freq="M"):
        a, b = cer_window(ref)
        assert 100 * (md.cer[b] / md.cer[a] - 1) == pytest.approx(md.ipc[ref], abs=1e-3)


def test_extend_cer_reproduce_la_serie_oficial(md):
    cut = T("2025-12-15")
    got = cb.extend_cer(md.cer.loc[:cut], md.ipc.loc["2025-11":"2026-06"])
    assert np.allclose(got / md.cer.loc[:got.index[-1]], 1, atol=2e-6)


def test_cer_base_coincide_con_valores_de_mercado(md):
    c = cb.base_cer(md)
    assert c["TZX26"] == pytest.approx(200.388, abs=1e-3)
    assert c["TZXD6"] == pytest.approx(271.0476, abs=1e-3)
    assert c["TX28"] == pytest.approx(22.5440, abs=1e-3)


def test_vencidos_convergen_a_su_pago_final(md):
    """Si una TEM, una emisión o un CER base estuvieran mal cargados, el último precio no cerraría."""
    c0, seen = cb.base_cer(md), 0
    for tk, r in md.instruments.iterrows():
        if r["maturity"] > md.prices.index[-1] or tk not in md.prices or r["coupon_pct"]:
            continue
        last = md.prices[tk].dropna()
        pay = md.calendar.adjust(r["maturity"])
        v = cb.final_value(r) if r["leg"] == "FIXED" else 100 * md.cer[md.calendar.cer_fixing(pay)] / c0[tk]
        assert -0.002 < v / last.iloc[-1] - 1 < 0.010, tk
        seen += 1
    assert seen > 50


def test_tir_coincide_con_un_tercero(md, snaps):
    """TEA publicada por argentinadatos.com para el cierre del 24-dic-2026."""
    t = snaps[T("2026-12-24")].table["tir"] * 100
    assert t["T15E7"] == pytest.approx(27.58, abs=0.02)
    assert t["S29E7"] == pytest.approx(27.52, abs=0.02)


def test_duracion_modificada_es_la_derivada_del_precio(md):
    r = md.instruments.loc["TX28"]
    s = T("2026-12-28")
    dates, cf = cb.cashflows(r, s, md.calendar)
    tau = np.array([(d - s).days / 365 for d in dates])
    assert cf.sum() > 40 and len(cf) == 4          # cuatro cuotas de 10% más intereses
    y = cb.ytm(36.0, tau, cf)
    p = lambda k: np.sum(cf * (1 + k) ** -tau)  # noqa: E731
    assert p(y) == pytest.approx(36.0, abs=1e-9)
    assert cb.modified_duration(y, tau, cf) == pytest.approx(-(p(y + 1e-6) - p(y - 1e-6)) / 2e-6 / p(y), rel=1e-6)
    assert cb.ytm(90.0, [0.5], [100.0]) == pytest.approx((100 / 90) ** 2 - 1)


def test_identidad_de_fisher(snaps):
    """(1+i) = (1+r)(1+π) en cada mes, y acumulado contra el índice implícito."""
    for s in list(snaps.values())[::25]:
        n = s.nodes
        lhs = 1 + n["nominal_pct"] / 100
        rhs = (1 + n["real_pct"] / 100) * (1 + n["breakeven_pct"] / 100)
        assert np.allclose(lhs, rhs, atol=1e-12)
        cum = np.log1p(n["breakeven_pct"].to_numpy(float) / 100).cumsum()
        assert np.allclose(cum, s.log_index(np.arange(1, len(n) + 1) / 12), atol=1e-12)


@pytest.mark.parametrize("method", list(cb.BASES))
def test_recupera_una_inflacion_conocida(md, method):
    """Con precios fabricados a tasa nominal 30% e inflación 2% mensual, el breakeven debe dar 2%."""
    t = T("2026-10-21")
    cal, s = md.calendar, md.calendar.settle(t)
    known = md.releases.latest_available("IPC", t)
    path = pd.Series(2.0, index=pd.period_range(known + 1, periods=40, freq="M"))
    cer = cb.extend_cer(md.cer.loc[:cer_window(known)[1]], path)
    c0 = cb.base_cer(md)
    fake = md.truncated(t)
    fake.prices = fake.prices.copy()
    for tk in fake.prices.columns[fake.prices.loc[t].notna()]:
        r = md.instruments.loc[tk]
        if r["coupon_pct"]:
            continue
        d = cal.adjust(r["maturity"])
        v = cb.final_value(r) if r["leg"] == "FIXED" else 100 * cer[cal.cer_fixing(d)] / c0[tk]
        fake.prices.loc[t, tk] = v * 1.30 ** (-(d - s).days / 365)
    be = cb.snapshot(fake, t, method).nodes["breakeven_pct"].iloc[:6]
    assert np.allclose(be, 2.0, atol=0.02)


def test_bonos_con_precio_ajustado_no_entran_en_la_curva(snaps):
    for s in snaps.values():
        cup = s.table[s.table["kind"] == "BONCER_CUPON"]
        assert cup["used"].isna().all()
