"""Convenciones de mercado argentinas: calendario hábil, conteo de días y reglas de disponibilidad.

Toda decisión de "¿qué se sabía el día t?" pasa por este módulo. Es el único lugar donde una
fecha de referencia (el mes del IPC, la fecha de encuesta del REM) se traduce a una fecha de
disponibilidad (la primera rueda en la que una mesa podía operar con el dato).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd

CER_LAG_BD = 10        # rezago contractual: 10 días hábiles antes del pago
SETTLE_BD = 1          # liquidación T+1 (plazo 24hs, el que cotiza en el feed)
INFO_LAG_BD = 1        # IPC 16:00 / REM ~18:00: recién son operables en la rueda siguiente


def days_30_360(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """30/360 con la regla que usa el Tesoro para capitalizar la TEM."""
    d1 = min(a.day, 30)
    d2 = 30 if (b.day == 31 and d1 == 30) else b.day
    return (b.year - a.year) * 360 + (b.month - a.month) * 30 + d2 - d1


@dataclass(frozen=True)
class MarketCalendar:
    holidays: tuple[str, ...]

    @cached_property
    def _bdc(self) -> np.busdaycalendar:
        return np.busdaycalendar(holidays=np.array(self.holidays, dtype="datetime64[D]"))

    def add_bd(self, d, n: int) -> pd.Timestamp:
        """Suma n días hábiles. Un día inhábil se ajusta antes hacia el lado opuesto al salto."""
        roll = "preceding" if n > 0 else "following"
        d64 = np.datetime64(pd.Timestamp(d), "D")
        return pd.Timestamp(np.busday_offset(d64, n, roll=roll, busdaycal=self._bdc))

    def adjust(self, d) -> pd.Timestamp:
        """Following: un vencimiento en día inhábil se paga el hábil siguiente."""
        d64 = np.datetime64(pd.Timestamp(d), "D")
        return pd.Timestamp(np.busday_offset(d64, 0, roll="following", busdaycal=self._bdc))

    def is_bd(self, d) -> bool:
        return bool(np.is_busday(np.datetime64(pd.Timestamp(d), "D"), busdaycal=self._bdc))

    def settle(self, trade_date) -> pd.Timestamp:
        return self.add_bd(trade_date, SETTLE_BD)

    def cer_fixing(self, pay_date) -> pd.Timestamp:
        """Fecha del CER que se aplica a un pago: 10 días hábiles antes."""
        return self.add_bd(pay_date, -CER_LAG_BD)


class ReleaseCalendar:
    """Fechas oficiales de publicación del IPC (INDEC) y del REM (BCRA)."""

    def __init__(self, table: pd.DataFrame, cal: MarketCalendar):
        self.cal = cal
        self._date: dict[tuple[str, pd.Period], pd.Timestamp] = {}
        for r in table.itertuples():
            self._date[(r.indicator, pd.Period(r.ref_month, "M"))] = pd.Timestamp(r.release_date)
        self._available: dict[tuple[str, pd.Period], pd.Timestamp] = {}

    def release_date(self, indicator: str, ref: pd.Period) -> pd.Timestamp:
        """Fecha oficial; si no está en la tabla usa una cota conservadora (tardía) del mes siguiente."""
        got = self._date.get((indicator, ref))
        if got is not None:
            return got
        day = 16 if indicator == "IPC" else 10
        return (ref + 1).to_timestamp() + pd.Timedelta(days=day - 1)

    def is_official(self, indicator: str, ref: pd.Period) -> bool:
        return (indicator, ref) in self._date

    def available_from(self, indicator: str, ref: pd.Period) -> pd.Timestamp:
        """Primera rueda cuyo cierre puede usar el dato (estrictamente posterior a la publicación)."""
        key = (indicator, ref)
        if key not in self._available:
            self._available[key] = self.cal.add_bd(self.release_date(indicator, ref), INFO_LAG_BD)
        return self._available[key]

    def latest_available(self, indicator: str, t: pd.Timestamp) -> pd.Period:
        """Último mes de referencia utilizable al cierre de t."""
        ref = pd.Timestamp(t).to_period("M")
        while self.available_from(indicator, ref) > pd.Timestamp(t):
            ref -= 1
        return ref


def cer_window(ref: pd.Period) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Tramo del CER que devenga el IPC del mes `ref`: del 15/(ref+1) al 15/(ref+2)."""
    a = (ref + 1).to_timestamp() + pd.Timedelta(days=14)
    b = (ref + 2).to_timestamp() + pd.Timedelta(days=14)
    return a, b
