"""Mercado vs. consenso: senda del REM en los mismos nodos, z-score y probabilidades.

Reglas anti-fuga: en t sólo existe la última encuesta REM cuya fecha de PUBLICACIÓN (no la de
encuesta, ni el mes de referencia) es anterior a t, y sólo los errores de pronóstico de meses cuyo
IPC ya se publicó.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .curves_breakeven import NODES, Snapshot

Z_WINDOW, Z_MIN = 250, 40            # ruedas para la volatilidad del diferencial
SLOPE_LAG = 10                       # ruedas para medir empinamiento / aplanamiento
HALF_LIFE = 24                       # meses: peso exponencial de los errores del REM
N_BOOT = 20000
QUANTS = ["p10", "p25", "median", "p75", "p90"]


# --------------------------------------------------------------- REM
def rem_path(md, t, first: pd.Period, months: int = 12) -> tuple[pd.DataFrame, pd.Period]:
    """Mediana y percentiles mensuales del último REM operable en t, para `months` meses desde `first`.

    La encuesta trae 7 meses explícitos. Más allá, el resto de la variación de 12 meses se reparte
    en partes iguales (columna `source` = 'cola_12m').
    """
    survey = md.releases.latest_available("REM", t)
    d = md.rem[md.rem["survey"] == survey]
    if d.empty:
        raise ValueError(f"Falta la encuesta REM {survey} en el caché")
    m = d[d["ref"] == "mensual"].assign(p=lambda x: pd.PeriodIndex(x["target"], freq="M")).set_index("p")
    m = m[QUANTS].sort_index()
    idx = pd.period_range(first, periods=months, freq="M")
    out = m.reindex(idx)
    out["source"] = np.where(out["median"].notna(), "encuesta", "cola_12m")
    ann = d[d["ref"] == "12m"]
    if out["median"].isna().any():
        last = m.index[-1]
        inside = m.loc[survey + 1:last, "median"]
        n_tail = 12 - len(inside)
        if len(ann) and n_tail > 0:
            tail = (np.log1p(ann["median"].iloc[0] / 100) - np.log1p(inside / 100).sum()) / n_tail
            med = 100 * np.expm1(tail)
        else:
            med = m["median"].iloc[-1]
        gap = out["median"].isna()
        for q in QUANTS:                      # misma dispersión que el último mes encuestado
            out.loc[gap, q] = med + (m[q].iloc[-1] - m["median"].iloc[-1])
    return out, survey


def log_index(monthly_pct: np.ndarray, v) -> np.ndarray:
    """ln del índice acumulado en reloj CER: lineal dentro de cada mes, igual que la fórmula del BCRA."""
    knots = np.r_[0.0, np.cumsum(np.log1p(np.asarray(monthly_pct, float) / 100))]
    return np.interp(np.atleast_1d(v), np.arange(len(knots)) / 12.0, knots)


# ---------------------------------------------------------- historia
def gap_history(md, snaps: dict[pd.Timestamp, Snapshot]) -> pd.DataFrame:
    """Diferencial agregado (promedio mensual a 6 meses), pendiente y z-score causal, rueda por rueda."""
    rows = []
    for t, s in snaps.items():
        be = s.nodes["breakeven_pct"].to_numpy()[:NODES]
        rem, survey = rem_path(md, t, s.first_month, NODES)
        med = rem["median"].to_numpy(float)
        v = NODES / 12.0
        g_be = 100 * np.expm1(float(s.log_index(v)[0]) / NODES)
        g_rem = 100 * np.expm1(float(log_index(med, v)[0]) / NODES)
        h = NODES // 2
        rows.append(dict(date=t, first_month=str(s.first_month), rem_survey=str(survey), be_avg=g_be, rem_avg=g_rem,
                         gap=g_be - g_rem, slope=be[h:].mean() - be[:h].mean(), rem_slope=med[h:].mean() - med[:h].mean(),
                         gap_front=be[:h].mean() - med[:h].mean(), gap_back=be[h:].mean() - med[h:].mean(),
                         rmse_nominal=s.nominal.rmse_bp, rmse_real=s.real.rmse_bp,
                         extrapolated=int(s.nodes["extrapolated"].iloc[:NODES].sum())))
    h = pd.DataFrame(rows).set_index("date")
    return add_scores(h)


def add_scores(h: pd.DataFrame) -> pd.DataFrame:
    """z = diferencial / volatilidad histórica del diferencial (ventana que termina en t−1)."""
    h = h.copy()
    past = h["gap"].shift(1)
    h["gap_vol"] = past.rolling(Z_WINDOW, min_periods=Z_MIN).std()
    h["gap_mean"] = past.rolling(Z_WINDOW, min_periods=Z_MIN).mean()
    h["z"] = h["gap"] / h["gap_vol"]
    h["z_centered"] = (h["gap"] - h["gap_mean"]) / h["gap_vol"]
    # pendiente: mediana de 3 ruedas para que un cierre malo no dispare la señal
    sl = h["slope"].rolling(3, min_periods=1).median()
    h["dslope"] = sl - sl.shift(SLOPE_LAG)
    h["dslope_z"] = h["dslope"] / h["dslope"].shift(1).rolling(Z_WINDOW, min_periods=Z_MIN).std()
    return h


# ------------------------------------------------------ probabilidad
@dataclass
class Fan:
    first: pd.Period
    survey: pd.Period
    monthly: pd.DataFrame       # cuantiles por mes
    paths: np.ndarray           # simulaciones mensuales en log (n × meses)
    n_errors: int
    eff_n: float


def rem_errors(md, t, h0: int, months: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectores de error relativo (ln IPC − ln REM)/REM por encuesta, con IPC ya publicado en t.

    Se remuestrean filas completas para conservar la correlación entre horizontes. Los horizontes
    posteriores al último encuestado (h>6) usan el error de h=6.
    """
    known = md.releases.latest_available("IPC", t)
    d = md.rem[(md.rem["ref"] == "mensual") & (md.rem["survey"] < known)].copy()
    d["tgt"] = pd.PeriodIndex(d["target"], freq="M")
    d["h"] = [(a - b).n for a, b in zip(d["tgt"], d["survey"])]
    d = d[(d["tgt"] <= known) & d["h"].between(0, 6)]
    act = d["tgt"].map(md.ipc)
    d["e"] = (100 * np.log1p(act / 100) - 100 * np.log1p(d["median"] / 100)) / d["median"].clip(lower=0.5)
    tab = d.pivot(index="survey", columns="h", values="e").reindex(columns=range(7))
    cols = [min(h0 + k, 6) for k in range(months)]
    tab = tab.dropna(subset=sorted(set(cols)))
    age = np.array([(known - s).n for s in tab.index], float)
    w = 0.5 ** (age / HALF_LIFE)
    return tab[cols].to_numpy(), w / w.sum()


def fan(md, t, first: pd.Period, months: int = NODES, bias: bool = False, n: int = N_BOOT, seed: int = 11) -> Fan:
    """Abanico por bootstrap de errores históricos del REM alrededor de la mediana vigente.

    bias=False centra el abanico en la mediana (el REM como pronóstico insesgado).
    bias=True conserva el sesgo histórico (el REM se quedó corto cuando la inflación aceleró).
    """
    path, survey = rem_path(md, t, first, months)
    med = path["median"].to_numpy(float)
    err, w = rem_errors(md, t, (first - survey).n, months)
    if not bias:
        err = err - w @ err
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(err), size=n, p=w)
    # suavizado del bootstrap (Silverman): pocos vectores, evita probabilidades escalonadas
    eff = 1 / np.sum(w ** 2)
    sd = np.sqrt(w @ (err - w @ err) ** 2)
    noise = rng.normal(size=(n, 1)) * sd * 0.9 * eff ** -0.2
    logs = 100 * np.log1p(med / 100) + (err[pick] + noise) * med
    q = np.quantile(logs, [.05, .10, .25, .5, .75, .90, .95], axis=0)
    mon = pd.DataFrame(100 * np.expm1(q.T / 100), index=path.index,
                       columns=["f05", "f10", "f25", "f50", "f75", "f90", "f95"])
    return Fan(first, survey, mon, logs / 100, len(err), float(eff))


def prob_above(f: Fan, snap: Snapshot, horizon: int) -> float:
    """P(IPC acumulado de los próximos `horizon` meses sin publicar > breakeven acumulado)."""
    target = float(snap.log_index(horizon / 12.0)[0])
    return float(np.mean(f.paths[:, :horizon].sum(1) > target))


def prob_above_monthly(f: Fan, be_pct: np.ndarray) -> np.ndarray:
    return (f.paths > np.log1p(np.asarray(be_pct)[: f.paths.shape[1]] / 100)).mean(0)


def calibration(md, snaps: dict, bias: bool) -> dict:
    """Prueba fuera de muestra: una observación por publicación del REM (mensual, con solapamiento)."""
    out = {}
    days = pd.DatetimeIndex(list(snaps))
    for H in (3, 6):
        p, hit, inside, e_be, e_rem = [], [], [], [], []
        for s in pd.period_range(days[0].to_period("M") - 1, days[-1].to_period("M"), freq="M"):
            t0 = md.releases.available_from("REM", s)
            pos = days.searchsorted(t0)
            if pos >= len(days) or t0 < days[0]:
                continue
            t = days[pos]
            snap = snaps[t]
            tgt = pd.period_range(snap.first_month, periods=H, freq="M")
            if tgt[-1] > md.ipc.index[-1]:
                continue
            f = fan(md, t, snap.first_month, H, bias, n=4000)
            act = float(np.log1p(md.ipc.loc[tgt[0]:tgt[-1]] / 100).sum())
            be = float(snap.log_index(H / 12)[0])
            tot = f.paths.sum(1)
            p.append(float(np.mean(tot > be)))
            hit.append(act > be)
            inside.append(np.quantile(tot, .10) <= act <= np.quantile(tot, .90))
            med = float(log_index(rem_path(md, t, snap.first_month, H)[0]["median"].to_numpy(float), H / 12)[0])
            e_be.append(100 * (act - be) / H)
            e_rem.append(100 * (act - med) / H)
        p, hit = np.array(p), np.array(hit, float)
        out[f"{H}m"] = dict(n=len(p), brier=float(np.mean((p - hit) ** 2)), brier_coin=0.25,
                            coverage_80=float(np.mean(inside)), freq_above=float(hit.mean()), mean_prob=float(p.mean()),
                            rmse_breakeven_pp=float(np.sqrt(np.mean(np.square(e_be)))),
                            rmse_rem_pp=float(np.sqrt(np.mean(np.square(e_rem)))),
                            bias_breakeven_pp=float(np.mean(e_be)), bias_rem_pp=float(np.mean(e_rem)))
    return out


# --------------------------------------------- ¿quién se movió antes?
def lead_events(md, snaps: dict, hist: pd.DataFrame, min_rev: float = 0.05) -> pd.DataFrame:
    """Para cada REM nuevo: ¿el diferencial previo apuntaba en la dirección en que se revisó el consenso?

    Es una lectura EX POST para anotar el gráfico. No alimenta ninguna señal.
    """
    rows = []
    for s in sorted(md.rem["survey"].unique()):
        rel = md.releases.release_date("REM", s)
        if rel <= hist.index[0] or rel > hist.index[-1] or (s - 1) not in set(md.rem["survey"]):
            continue
        a = md.rem[(md.rem.survey == s - 1) & (md.rem.ref == "mensual")].set_index("target")["median"]
        b = md.rem[(md.rem.survey == s) & (md.rem.ref == "mensual")].set_index("target")["median"]
        common = [k for k in a.index.intersection(b.index) if pd.Period(k, "M") > s]
        rev = float((b[common] - a[common]).mean())
        survey_end = pd.Timestamp(md.rem[md.rem.survey == s]["survey_date"].iloc[0])
        # la encuesta dura unas 3 ruedas: la ventana termina antes de que empiece
        cutoff = md.calendar.add_bd(survey_end, -4)
        window = hist.loc[(hist.index <= cutoff) & (hist["rem_survey"] == str(s - 1))].tail(5)
        if len(window) < 3:
            continue
        g = float(window["gap"].mean())
        rows.append(dict(survey=str(s), release=rel, before=window.index[-1], gap_before=g, z_before=float(window["z"].mean()),
                         revision_pp=rev, material=abs(rev) >= min_rev, market_led=abs(rev) >= min_rev and np.sign(g) == np.sign(rev)))
    return pd.DataFrame(rows)


def lead_regression(ev: pd.DataFrame) -> dict:
    """Revisión del REM contra el diferencial previo, con errores HAC."""
    if len(ev) < 8:
        return {}
    r = sm.OLS(ev["revision_pp"], sm.add_constant(ev["gap_before"])).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    m = ev[ev["material"]]
    return dict(n=int(len(ev)), beta=float(r.params["gap_before"]), t=float(r.tvalues["gap_before"]),
                r2=float(r.rsquared), material=int(len(m)), hit_rate=float(m["market_led"].mean()) if len(m) else None)
