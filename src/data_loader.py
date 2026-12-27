"""Ingesta, caché acumulativo y carga con procedencia explícita.

Modos
-----
cache      (por defecto) lee `data/cache/*.csv`. No toca la red.
live       refresca el caché desde los feeds públicos y después lo lee. Si un feed falla, conserva
           el caché previo y lo deja asentado en `status`: nunca rellena con valores inventados.
synthetic  genera un mercado artificial SOLO si se lo pide de forma explícita. La lámina y
           `summary.json` quedan marcados como sintéticos.

El feed histórico de BYMA es una ventana móvil de ~2 años: por eso el caché se fusiona y nunca se
pisa. Borrarlo implica perder historia que ya no se puede volver a bajar.
"""
from __future__ import annotations

import hashlib
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .conventions import MarketCalendar, ReleaseCalendar, cer_window

ROOT = Path(__file__).resolve().parents[1]
REF, CACHE = ROOT / "data" / "reference", ROOT / "data" / "cache"

BYMA = ("https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/chart/"
        "historical-series/history?symbol={t}%2024HS&resolution=D&from={a}&to={b}")
BCRA = "https://api.bcra.gob.ar/estadisticas/v4.0/Monetarias/{v}?desde={a}&hasta={b}&limit=3000&offset={o}"
REM_XLSX = ("https://www.bcra.gob.ar/archivos/Pdfs/PublicacionesEstadisticas/informes/"
            "relevamiento-expectativas-mercado-historico.xlsx")
LIVE_LISTS = ("https://api.argentinadatos.com/v1/finanzas/letras",
              "https://api.argentinadatos.com/v1/finanzas/bonos-cer")
BCRA_VARS = {"cer": 30, "ipc": 27, "repo": 150}
KEYS = {"prices": ["date", "ticker"], "cer": ["date"], "ipc": ["ref_month"], "repo": ["date"],
        "rem": ["survey_date", "ref", "target"]}
FILES = {"prices_fixed": "prices", "prices_cer": "prices", "cer": "cer", "ipc": "ipc", "repo": "repo",
         "rem": "rem"}


class DataUnavailable(RuntimeError):
    """Falta un insumo. Se informa y se corta: no se inventan datos."""


@dataclass
class MarketData:
    mode: str
    instruments: pd.DataFrame
    prices: pd.DataFrame          # panel fecha × ticker (cierre $ por VN 100)
    volume: pd.DataFrame
    cer: pd.Series
    ipc: pd.Series                # variación mensual en %, índice = Period[M]
    rem: pd.DataFrame
    repo: pd.Series               # TNA a 1 día (%)
    calendar: MarketCalendar
    releases: ReleaseCalendar
    status: dict = field(default_factory=dict)

    def truncated(self, t) -> "MarketData":
        """Copia con todo lo observado después de t borrado (para probar que no hay look-ahead)."""
        t = pd.Timestamp(t)
        known_ipc = self.releases.latest_available("IPC", t)
        known_rem = self.releases.latest_available("REM", t)
        return MarketData(
            self.mode, self.instruments, self.prices.loc[:t], self.volume.loc[:t],
            self.cer.loc[:cer_window(known_ipc)[1]], self.ipc.loc[:known_ipc],
            self.rem[self.rem["survey"] <= known_rem], self.repo.loc[:t],
            self.calendar, self.releases, dict(self.status))


# ------------------------------------------------------------------ red
def _get(url: str, tries: int = 3) -> bytes:
    err: Exception | None = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - se reporta en status
            err = e
            time.sleep(1.0 + k)
    raise DataUnavailable(f"{url.split('?')[0]}: {err}")


def _fetch_prices(ticker: str) -> pd.DataFrame:
    d = json.loads(_get(BYMA.format(t=ticker, a=1577836800, b=int(time.time()) + 86400)))
    if d.get("s") != "ok" or not d.get("t"):
        return pd.DataFrame(columns=["date", "ticker", "close", "volume"])
    day = pd.to_datetime(d["t"], unit="s", utc=True).tz_convert("America/Argentina/Buenos_Aires")
    return pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "ticker": ticker, "close": d["c"], "volume": d["v"]})


def _fetch_bcra(var: int, start: str) -> pd.DataFrame:
    out, off = [], 0
    while True:
        end = (pd.Timestamp.now() + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
        d = json.loads(_get(BCRA.format(v=var, a=start, b=end, o=off)))
        rows = [r for block in d["results"] for r in block["detalle"]]
        out += rows
        off += 3000
        if len(rows) < 3000:
            break
    if not out:
        raise DataUnavailable(f"BCRA variable {var} sin datos")
    return pd.DataFrame(out).rename(columns={"fecha": "date", "valor": "value"}).sort_values("date")


def parse_rem(raw: bytes) -> pd.DataFrame:
    d = pd.read_excel(io.BytesIO(raw), sheet_name="Base de Datos Completa", header=1)
    d = d[d["Variable"].astype(str).str.contains(r"IPC nivel general", regex=True)]
    monthly = d[d["Referencia"] == "var. % mensual"].copy()
    monthly["ref"], monthly["target"] = "mensual", pd.to_datetime(monthly["Período"]).dt.strftime("%Y-%m")
    ann = d[d["Período"].astype(str).str.contains("12 meses")].copy()
    ann["ref"], ann["target"] = "12m", "12m"
    # En los meses en que conviven IPC-GBA e IPC Nacional se prefiere el Nacional.
    d = pd.concat([monthly, ann])
    d["gba"] = d["Variable"].str.contains("GBA")
    d["survey_date"] = pd.to_datetime(d["Fecha de pronóstico"]).dt.strftime("%Y-%m-%d")
    d = d.sort_values("gba").drop_duplicates(["survey_date", "ref", "target"])
    ren = {"Mediana": "median", "Percentil 10": "p10", "Percentil 25": "p25", "Percentil 75": "p75",
           "Percentil 90": "p90", "Desvío": "sd", "Cantidad de participantes": "n"}
    return d.rename(columns=ren)[["survey_date", "ref", "target", *ren.values()]].sort_values(
        ["survey_date", "ref", "target"])


def _merge(name: str, new: pd.DataFrame) -> int:
    """Fusiona con el caché: lo nuevo actualiza, lo viejo no se borra nunca."""
    path, key = CACHE / f"{name}.csv", KEYS[FILES[name]]
    old = pd.read_csv(path, dtype={k: str for k in key}) if path.exists() else None
    full = new if old is None else pd.concat([old, new])
    full = full.drop_duplicates(key, keep="last").sort_values(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(path, index=False)
    return len(full) - (0 if old is None else len(old))


def refresh_cache() -> dict:
    """Actualiza cada fuente por separado. Un feed caído no invalida a los demás ni borra historia."""
    ins = _instruments()
    today = pd.Timestamp.now().normalize()
    status: dict = {"attempted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "feeds": {}}

    def run(name, fn):
        try:
            status["feeds"][name] = {"ok": True, "new_rows": fn()}
        except Exception as e:  # noqa: BLE001
            status["feeds"][name] = {"ok": False, "error": str(e)[:300]}

    def prices(leg):
        path = CACHE / f"prices_{leg.lower()}.csv"
        have = set(pd.read_csv(path, usecols=["ticker"])["ticker"]) if path.exists() else set()
        sel = ins[(ins["leg"] == leg) & ((ins["maturity"] >= today) | ~ins.index.isin(have))]
        with ThreadPoolExecutor(6) as ex:
            got = pd.concat(list(ex.map(_fetch_prices, sel.index)))
        now = pd.Timestamp.now("America/Argentina/Buenos_Aires")
        if now.hour < 17:                      # no guardar una rueda todavía abierta como cierre
            got = got[got["date"] < now.strftime("%Y-%m-%d")]
        if got.empty:
            raise DataUnavailable("BYMA no devolvió precios")
        return _merge(f"prices_{leg.lower()}", got)

    def ipc():
        d = _fetch_bcra(BCRA_VARS["ipc"], "2016-01-01")
        return _merge("ipc", pd.DataFrame({"ref_month": d["date"].str[:7], "value": d["value"]}))

    run("prices_fixed", lambda: prices("FIXED"))
    run("prices_cer", lambda: prices("CER"))
    run("cer", lambda: _merge("cer", _fetch_bcra(BCRA_VARS["cer"], "2016-01-01")))
    run("ipc", ipc)
    run("repo", lambda: _merge("repo", _fetch_bcra(BCRA_VARS["repo"], "2016-01-01")))
    run("rem", lambda: _merge("rem", parse_rem(_get(REM_XLSX))))
    status["unmapped_tickers"] = _unmapped(ins)
    status["sha256"] = {n: hashlib.sha256((CACHE / f"{n}.csv").read_bytes()).hexdigest()[:16]
                        for n in FILES if (CACHE / f"{n}.csv").exists()}
    (CACHE / "MANIFEST.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    return status


def _unmapped(ins: pd.DataFrame) -> list[str] | None:
    """Emisiones que ya cotizan y no están en `instruments.csv` (hay que cargar su TEM)."""
    try:
        out: list[str] = []
        for url in LIVE_LISTS:
            d = json.loads(_get(url, tries=2))
            out += [x["ticker"] for x in d.get("letras", d.get("bonos", []))]
        pat = r"^(S|X)\d{2}[A-Z]\d$|^T\d{2}[A-Z]\d$|^TZX[A-Z]?\d{1,2}$"
        s = pd.Series(sorted(set(out)))
        return s[s.str.match(pat) & ~s.isin(ins.index)].tolist()
    except DataUnavailable:
        return None


# ---------------------------------------------------------------- carga
def _instruments() -> pd.DataFrame:
    d = pd.read_csv(REF / "instruments.csv", parse_dates=["issue", "maturity", "amort_first"])
    return d.set_index("ticker")


def _calendars() -> tuple[MarketCalendar, ReleaseCalendar]:
    cal = MarketCalendar(tuple(pd.read_csv(REF / "holidays.csv")["date"]))
    return cal, ReleaseCalendar(pd.read_csv(REF / "release_calendar.csv"), cal)


def _read(name: str) -> pd.DataFrame:
    p = CACHE / f"{name}.csv"
    if not p.exists():
        raise DataUnavailable(f"Falta {p.relative_to(ROOT)}. Corré `--refresh` o cargá el CSV. "
                              "El modo sintético existe, pero hay que pedirlo con `--synthetic`.")
    return pd.read_csv(p)


def prepare_rem(rem: pd.DataFrame) -> pd.DataFrame:
    rem = rem.copy()
    rem["survey"] = pd.PeriodIndex(pd.to_datetime(rem["survey_date"]), freq="M")
    return rem.reset_index(drop=True)


def load(mode: str = "cache") -> MarketData:
    if mode == "synthetic":
        return synthetic_market()
    if mode not in {"cache", "live"}:
        raise ValueError(mode)
    refresh = refresh_cache() if mode == "live" else None
    ins = _instruments()
    cal, rel = _calendars()
    px = pd.concat([_read("prices_fixed"), _read("prices_cer")])
    px["date"] = pd.to_datetime(px["date"])
    bad = ~(px["close"] > 0)
    px = px[~bad]
    prices = px.pivot(index="date", columns="ticker", values="close").sort_index()
    volume = px.pivot(index="date", columns="ticker", values="volume").reindex_like(prices).fillna(0.0)
    cer = _read("cer").assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["value"].sort_index()
    repo = _read("repo").assign(date=lambda d: pd.to_datetime(d["date"])).set_index("date")["value"].sort_index()
    ipc = _read("ipc")
    ipc = pd.Series(ipc["value"].to_numpy(float), index=pd.PeriodIndex(ipc["ref_month"], freq="M")).sort_index()
    man = CACHE / "MANIFEST.json"
    status = refresh or (json.loads(man.read_text()) if man.exists() else {})
    status = dict(status, discarded_nonpositive_prices=int(bad.sum()))
    if len(cer) != (cer.index[-1] - cer.index[0]).days + 1:
        raise DataUnavailable("La serie del CER tiene huecos de calendario")
    return MarketData(mode, ins, prices, volume, cer, ipc, prepare_rem(_read("rem")), repo, cal, rel, status)


# ------------------------------------------------------------ sintético
def synthetic_market(seed: int = 7) -> MarketData:
    """Mercado artificial con breakeven = REM + ruido AR(1). Para pruebas y demos, nunca por defecto."""
    from .curves_breakeven import cashflows, extend_cer  # import diferido: evita el ciclo

    rng = np.random.default_rng(seed)
    ins = _instruments()
    cal, rel = _calendars()
    days = pd.bdate_range("2024-12-27", "2026-12-24")
    days = pd.DatetimeIndex([d for d in days if cal.is_bd(d)])
    months = pd.period_range("2016-01", "2030-12", freq="M")
    trend = np.interp(np.arange(len(months)), [0, 100, 120, len(months) - 1], [2.5, 4.0, 2.2, 1.2])
    ipc_all = pd.Series(np.round(np.clip(trend + rng.normal(0, 0.3, len(months)), 0.2, None), 1), index=months)
    start = pd.Series([10.0], index=[pd.Timestamp("2016-02-15")])
    cer_all = extend_cer(start, ipc_all.loc["2016-01":])
    rows = []
    for s in pd.period_range("2016-06", "2026-11", freq="M"):
        for h in range(7):
            med = max(0.1, ipc_all[s + h] + rng.normal(0, 0.15 + 0.08 * h))
            w = 0.15 + 0.05 * h
            rows.append([str(s.to_timestamp("M").date()), "mensual", str(s + h), med, med - 1.3 * w,
                         med - 0.7 * w, med + 0.7 * w, med + 1.3 * w, w, 40])
        ia = 100 * (np.prod(1 + ipc_all.loc[s + 1:s + 12] / 100) - 1)
        rows.append([str(s.to_timestamp("M").date()), "12m", "12m", ia, ia * .9, ia * .95, ia * 1.05, ia * 1.1, 1., 40])
    rem = pd.DataFrame(rows, columns=["survey_date", "ref", "target", "median", "p10", "p25", "p75", "p90", "sd", "n"])
    gap = np.zeros(len(days))
    for i in range(1, len(days)):
        gap[i] = 0.97 * gap[i - 1] + rng.normal(0, 0.03)
    px = pd.DataFrame(index=days, columns=ins.index, dtype=float)
    for i, t in enumerate(days):
        s = cal.settle(t)
        rn = 0.30 - 0.03 * i / len(days)
        for tk, r in ins.iterrows():
            if not (r["issue"] <= t and s < r["maturity"]):
                continue
            dates, cf = cashflows(r, s, cal)
            tau = np.array([(d - s).days / 365 for d in dates])
            if r["leg"] == "CER":
                base = cer_all.asof(cal.cer_fixing(r["issue"]))
                fix = np.array([cer_all.asof(cal.cer_fixing(d)) for d in dates])
                cf = cf * fix / base * np.exp(12 * gap[i] / 100 * tau)
            px.loc[t, tk] = float(np.sum(cf * (1 + rn) ** -tau) * (1 + rng.normal(0, 4e-4)))
    ipc = ipc_all.loc[:"2026-11"]
    repo = pd.Series(24.0, index=days)
    return MarketData("synthetic", ins, px.dropna(axis=1, how="all"), px.notna().astype(float).dropna(axis=1, how="all") * 1e9,
                      cer_all.loc[:"2027-01-15"], ipc, prepare_rem(rem), repo, cal, rel, {"synthetic_seed": seed})
