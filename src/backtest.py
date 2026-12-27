"""Backtest CER vs. tasa fija, neutral en duración y sin fuga de datos.

Línea de tiempo
---------------
cierre t      señal: curvas de t + último REM/IPC con publicación < t
cierre t+lag  ejecución (lag = 1 rueda por defecto) al cierre de ese día, pagando costo
t+lag → …     recién desde ahí corre el resultado

Ambas canastas se construyen con la MISMA duración modificada D*. Rotar de una a otra cambia la
exposición a inflación y deja constante la exposición a tasa (real en CER, nominal en tasa fija).

Señal, fijada a priori y no optimizada:
    score = −0,7·recorte(z / 1,5) + 0,3·recorte(Δpendiente_z / 1,5)      recorte en [−1, 1]
z < 0 (breakeven bajo el REM) favorece CER; el empinamiento de breakevens también.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize

from .conventions import ReleaseCalendar
from .curves_breakeven import Snapshot

Z0, W_LEVEL, W_SLOPE = 1.5, 0.7, 0.3
STEP = 0.25                       # la posición sólo cambia de a cuartos
TARGET_MD = 0.40                  # años; se recorta si alguna pata no llega
MIN_DAYS, CAP = 30, 0.50
ANN = 242                         # ruedas por año en BYMA
COSTS = (0, 5, 10)


# ------------------------------------------------------------- señal
def positions(h: pd.DataFrame, z0: float = Z0, w_level: float = W_LEVEL, w_slope: float = W_SLOPE,
              z_col: str = "z") -> pd.Series:
    """Posición objetivo en [−1, 1]: +1 = todo CER, −1 = todo tasa fija, 0 = mitad y mitad."""
    score = -w_level * (h[z_col] / z0).clip(-1, 1) + w_slope * (h["dslope_z"].fillna(0) / z0).clip(-1, 1)
    pos, cur = [], 0.0
    for v in score:
        if np.isfinite(v) and abs(v - cur) >= STEP:       # histéresis: evita operar por ruido
            cur = float(np.round(v / STEP) * STEP)
        pos.append(cur if np.isfinite(v) else np.nan)
    return pd.Series(pos, index=h.index, name="position")


# ---------------------------------------------------------- canastas
def basket(anchor: pd.Series, dur: pd.Series, target: float) -> pd.Series:
    """Pesos ≥ 0 que suman 1, clavan la duración objetivo y se apartan lo mínimo de `anchor`."""
    d, a = dur.to_numpy(float), (anchor / anchor.sum()).to_numpy(float)
    n = len(d)
    cap = max(CAP, 1.5 / n)
    lo, hi = np.argsort(d)[0], np.argsort(d)[-1]
    x0 = np.zeros(n)
    x0[hi] = (target - d[lo]) / (d[hi] - d[lo]) if d[hi] > d[lo] else 1.0
    x0[lo] += 1 - x0[hi]
    for c in (cap, 1.0):
        r = minimize(lambda w: np.sum((w - a) ** 2), x0, jac=lambda w: 2 * (w - a), method="SLSQP",
                     bounds=[(0, c)] * n, options=dict(maxiter=200, ftol=1e-12),
                     constraints=[dict(type="eq", fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(n)),
                                  dict(type="eq", fun=lambda w: 10 * (w @ d - target), jac=lambda w: 10 * d)])
        if r.success and abs(r.x @ d - target) < 1e-6 and abs(r.x.sum() - 1) < 1e-6:
            w = np.where(r.x < 1e-9, 0, r.x)
            return pd.Series(w / w.sum(), index=dur.index)      # el optimizador cierra a 1e-6; acá se cierra exacto
    return pd.Series(x0, index=dur.index)


@dataclass
class Panels:
    """Insumos diarios que comparten todas las simulaciones."""

    marks: pd.DataFrame            # precio válido (operado y coherente con la curva del mismo día)
    ret: pd.DataFrame              # retorno diario por papel; sin marca = 0 y se pone al día después
    carry: pd.DataFrame            # retorno a TIR constante
    baskets: dict = field(default_factory=dict)     # fecha de decisión → (w_cer, w_fija, D*, MDs)


def build_panels(md, snaps: dict[pd.Timestamp, Snapshot]) -> Panels:
    days = pd.DatetimeIndex(list(snaps))
    px = md.prices.reindex(days).where(md.volume.reindex(days) > 0)
    tir = {}
    for t, s in snaps.items():
        bad = s.table.index[s.table["used"].eq(False)]      # atípico contra la curva de ESE día
        px.loc[t, bad] = np.nan
        tir[t] = s.table["tir"]
    filled = px.ffill()
    ret = (filled / filled.shift(1) - 1).fillna(0.0)
    y = pd.DataFrame(tir).T.reindex(columns=px.columns).ffill().shift(1)
    settle = pd.Series([md.calendar.settle(t) for t in days], index=days)
    dt = settle.diff().dt.days.fillna(0)
    fix = pd.Series([float(md.cer.loc[md.calendar.cer_fixing(s)]) for s in settle], index=days)
    infl = fix / fix.shift(1)
    carry = (1 + y).pow(dt / 365.0, axis=0) - 1
    cer_cols = [c for c in px if md.instruments.loc[c, "leg"] == "CER"]
    carry[cer_cols] = (1 + carry[cer_cols]).mul(infl, axis=0) - 1
    return Panels(px, ret, carry.fillna(0.0))


def eligible(md, snap: Snapshot, days: pd.DatetimeIndex, leg: str) -> pd.DataFrame:
    """Papeles operables con lo observado hasta t: curva sana, plazo mínimo y liquidez reciente."""
    t = snap.date
    tab = snap.table[(snap.table.leg == leg) & snap.table["used"].eq(True) & (snap.table.days >= MIN_DAYS)]
    i = days.get_loc(t)
    vol = md.volume.loc[days[max(0, i - 9): i + 1], tab.index]
    liquid = (vol.tail(5) > 0).sum() >= min(3, len(vol))
    return tab[liquid].assign(adv=vol.median()[liquid])


def decide_basket(md, snap: Snapshot, days, prev: dict | None) -> dict | None:
    fx, ce = eligible(md, snap, days, "FIXED"), eligible(md, snap, days, "CER")
    ce = ce[ce.md <= 1.2]
    if len(fx) < 2 or len(ce) < 2:
        return None
    lo, hi = max(fx.md.min(), ce.md.min()), min(fx.md.max(), ce.md.max())
    target = float(np.clip(TARGET_MD, lo + 0.02, 0.92 * hi))
    out = dict(target=target)
    for leg, d in (("CER", ce), ("FIXED", fx)):
        anchor = np.sqrt(d.adv.clip(lower=1.0))
        anchor = anchor / anchor.sum()
        if prev is not None:                 # minimiza rotación: parte de lo que ya se tiene
            old = prev[leg].reindex(d.index).fillna(0.0)
            if old.sum() > 0.2:
                anchor = 0.75 * old / old.sum() + 0.25 * anchor
        w = basket(anchor, d.md, target)
        out[leg], out[f"md_{leg}"] = w[w > 0], float(w @ d.md)
    return out


# -------------------------------------------------------- simulación
@dataclass
class Result:
    name: str
    returns: pd.DataFrame            # columnas 0, 5, 10 pb
    turnover: pd.Series
    carry: pd.Series
    trades: pd.DataFrame


def simulate(name: str, plan: dict[pd.Timestamp, tuple[pd.Series, dict]], pan: Panels, start, end) -> Result:
    """`plan`: fecha de EJECUCIÓN → (pesos objetivo, metadatos). El resultado corre desde el día siguiente."""
    days = pan.ret.loc[start:end].index
    R, C = pan.ret, pan.carry
    w = pd.Series(dtype=float)
    gross, turn, car, trades = [], [], [], []
    for t in days:
        g = c = tv = 0.0
        if len(w):
            r = R.loc[t, w.index]
            g, c = float(w @ r), float(w @ C.loc[t, w.index])
            w = w * (1 + r) / (1 + g)
        if t in plan:
            tgt, meta = plan[t]
            idx = w.index.union(tgt.index)
            old, new = w.reindex(idx).fillna(0.0), tgt.reindex(idx).fillna(0.0)
            dw = new - old
            tv = float(dw.abs().sum())
            for k in idx[dw.abs() > 1e-10]:
                trades.append(dict(exec_date=t, ticker=k, side="COMPRA" if dw[k] > 0 else "VENTA", weight_before=old[k],
                                   weight_after=new[k], delta=dw[k], price=pan.marks[k].loc[:t].ffill().iloc[-1], **meta))
            w = new[new > 0]
        gross.append(g)
        turn.append(tv)
        car.append(c)
    gross, turn = pd.Series(gross, days), pd.Series(turn, days)
    ret = pd.DataFrame({b: (1 + gross) * (1 - turn * b / 1e4) - 1 for b in COSTS})
    return Result(name, ret, turn, pd.Series(car, days), pd.DataFrame(trades))


def make_plan(md, snaps, h: pd.DataFrame, pos: pd.Series, pan: Panels, lag: int, start, mode: str = "tactical"):
    """Convierte señales en órdenes. Decide con datos de t y ejecuta en t+lag."""
    days = pd.DatetimeIndex(list(snaps))
    plan, log, prev, last_p, week = {}, [], None, None, None
    for i, t in enumerate(days):
        if t < start or i + lag >= len(days):
            continue
        p = {"tactical": pos.get(t, np.nan), "cer": 1.0, "fija": -1.0, "neutral": 0.0}[mode]
        if not np.isfinite(p):
            continue
        wk = t.isocalendar()[:2]
        new_week, moved = wk != week, last_p is None or p != last_p
        if not (new_week or moved):
            continue
        if t not in pan.baskets:
            pan.baskets[t] = decide_basket(md, snaps[t], days, prev)
        b = pan.baskets[t]
        if b is None:
            continue
        wc = (1 + p) / 2
        tgt = pd.concat([wc * b["CER"], (1 - wc) * b["FIXED"]])
        meta = dict(signal_date=t, reason="señal" if moved else "rebalanceo semanal", position=p, z=h["z"].get(t, np.nan),
                    target_md=b["target"], md_cer=b["md_CER"], md_fixed=b["md_FIXED"])
        plan[days[i + lag]] = (tgt[tgt > 0], meta)
        log.append(dict(signal_date=t, exec_date=days[i + lag], position=p, target=b["target"],
                        md_cer=b["md_CER"], md_fixed=b["md_FIXED"],
                        md_portfolio=wc * b["md_CER"] + (1 - wc) * b["md_FIXED"]))
        prev, last_p, week = b, p, wk
    return plan, pd.DataFrame(log)


# ---------------------------------------------------------- métricas
def risk_free(md, days: pd.DatetimeIndex) -> pd.Series:
    """Pases a 1 día entre terceros (BCRA): tasa del día anterior por días corridos."""
    r = md.repo.reindex(md.repo.index.union(days)).ffill().reindex(days).shift(1).bfill()
    dt = pd.Series(days, index=days).diff().dt.days.fillna(1)
    return r / 100 * dt / 365


def sharpe(x: pd.Series) -> float:
    return float(x.mean() / x.std() * np.sqrt(ANN)) if x.std() > 0 else float("nan")


def max_dd(x: pd.Series) -> float:
    eq = np.r_[1.0, (1 + x).cumprod()]
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def sharpe_ci(x: pd.Series, n: int = 2000, block: int = 10, seed: int = 5) -> list[float]:
    """IC 90% por bootstrap de bloques circulares."""
    v, rng = x.to_numpy(), np.random.default_rng(seed)
    T, k = len(v), int(np.ceil(len(v) / block))
    st = rng.integers(0, T, size=(n, k))
    idx = ((st[:, :, None] + np.arange(block)) % T).reshape(n, -1)[:, :T]
    s = v[idx]
    sh = s.mean(1) / s.std(1, ddof=1) * np.sqrt(ANN)
    return [float(q) for q in np.quantile(sh, [.05, .95])]


def metrics(res: Result, rf: pd.Series, bench: Result | None = None, start=None) -> dict:
    out = {}
    for b in COSTS:
        r = res.returns[b].loc[start:]
        ex = (r - rf.reindex(r.index))
        d = dict(total_return=float((1 + r).prod() - 1), ann_return=float((1 + r).prod() ** (ANN / len(r)) - 1),
                 ann_vol=float(r.std() * np.sqrt(ANN)), sharpe=sharpe(ex), max_drawdown=max_dd(r),
                 max_drawdown_excess=max_dd(ex), hit_rate_daily=float((ex > 0).mean()))
        if bench is not None:
            a = r - bench.returns[b].loc[start:]
            wk = a.groupby(a.index.to_period("W")).sum()
            act = wk[wk.abs() > 1e-7]
            d |= dict(alpha_total_pp=float(100 * a.sum()), alpha_sharpe=sharpe(a), alpha_sharpe_ci90=sharpe_ci(a),
                      hit_rate_weekly=float((act > 0).mean()), active_weeks=int(len(act)))
        out["bruto" if b == 0 else f"neto_{b}pb"] = d
    c = res.carry.loc[start:]
    out["carry_acumulado"] = float((1 + c).prod() - 1)
    out["precio_acumulado"] = float((1 + res.returns[0].loc[start:]).prod() / (1 + c).prod() - 1)
    out["rotacion_anual"] = float(res.turnover.loc[start:].iloc[1:].sum() / len(c) * ANN)
    return out


# ------------------------------------------------------- corrida total
@dataclass
class Backtest:
    results: dict[str, Result]
    position: pd.Series
    log: pd.DataFrame
    metrics: dict
    spread: pd.Series             # CER − tasa fija, bruto, misma duración
    quadrants: pd.DataFrame
    lag_sensitivity: pd.DataFrame
    param_sensitivity: pd.DataFrame
    start: pd.Timestamp
    end: pd.Timestamp
    rf: pd.Series


def first_tradable(h: pd.DataFrame) -> pd.Timestamp:
    return h.index[h["z"].notna()][0]


def run(md, snaps, h: pd.DataFrame, lag: int = 1, extras: bool = True) -> Backtest:
    days = pd.DatetimeIndex(list(snaps))
    pan = build_panels(md, snaps)
    start = first_tradable(h)
    first_exec, end = days[days.get_loc(start) + lag], days[-1]
    pos = positions(h)
    res, log = {}, None
    for mode, name in (("tactical", "tactica"), ("fija", "pasiva_fija"), ("cer", "pasiva_cer"), ("neutral", "neutral_50_50")):
        plan, lg = make_plan(md, snaps, h, pos, pan, lag, start, mode)
        res[name] = simulate(name, plan, pan, first_exec, end)
        log = lg if mode == "tactical" else log
    rf = risk_free(md, res["tactica"].returns.index)
    met = {k: metrics(v, rf, res["neutral_50_50"] if k == "tactica" else None) for k, v in res.items()}
    spread = res["pasiva_cer"].returns[0] - res["pasiva_fija"].returns[0]
    met["spread_cer_menos_fija"] = dict(sharpe=sharpe(spread), total_pp=float(100 * spread.sum()), max_drawdown=max_dd(spread))
    quad = quadrants(h, spread)
    lags = params = pd.DataFrame()
    if extras:
        rows = []
        last_common = days[days.get_loc(start) + 5]          # misma ventana para todos los rezagos
        for L in (1, 2, 3, 5):
            plan, _ = make_plan(md, snaps, h, pos, pan, L, start)
            a = simulate("t", plan, pan, days[days.get_loc(start) + L], end)
            plan, _ = make_plan(md, snaps, h, pos, pan, L, start, "neutral")
            n = simulate("n", plan, pan, days[days.get_loc(start) + L], end)
            m = metrics(a, rf, n, start=last_common)
            rows.append(dict(lag=L, **{f"{q}_{c}": m[c][q] for c in ("bruto", "neto_5pb", "neto_10pb")
                                       for q in ("sharpe", "alpha_sharpe", "alpha_total_pp", "total_return")}))
        lags = pd.DataFrame(rows).set_index("lag")
        rows = []
        for z0 in (1.0, 1.5, 2.0):
            for ws in (0.0, 0.3, 0.6):
                plan, _ = make_plan(md, snaps, h, positions(h, z0, 1 - ws, ws), pan, lag, start)
                m = metrics(simulate("t", plan, pan, first_exec, end), rf, res["neutral_50_50"])["neto_5pb"]
                rows.append(dict(z0=z0, w_slope=ws, sharpe=m["sharpe"], alpha_sharpe=m["alpha_sharpe"], alpha_pp=m["alpha_total_pp"]))
        for col in ("z_centered",):
            plan, _ = make_plan(md, snaps, h, positions(h, z_col=col), pan, lag, start)
            m = metrics(simulate("t", plan, pan, first_exec, end), rf, res["neutral_50_50"])["neto_5pb"]
            rows.append(dict(z0=Z0, w_slope=W_SLOPE, z=col, sharpe=m["sharpe"], alpha_sharpe=m["alpha_sharpe"], alpha_pp=m["alpha_total_pp"]))
        params = pd.DataFrame(rows)
    return Backtest(res, pos, log, met, spread, quad, lags, params, first_exec, end, rf)


def quadrants(h: pd.DataFrame, spread: pd.Series, fwd: int = 5, lag: int = 1) -> pd.DataFrame:
    """Retorno medio CER − tasa fija en las 5 ruedas posteriores a la ejecución, por estado en t."""
    lvl = h["be_avg"] > h["be_avg"].shift(1).rolling(250, min_periods=40).median()
    stp = h["slope"].rolling(3, min_periods=1).median() > h["slope"].shift(1).rolling(250, min_periods=40).median()
    ok = h["slope"].shift(1).rolling(250, min_periods=40).median().notna()
    s = spread.reindex(h.index)
    f = sum(s.shift(-(lag + k)) for k in range(1, fwd + 1)) * 1e4
    d = pd.DataFrame(dict(level=np.where(lvl, "alta", "baja"), slope=np.where(stp, "empinada", "aplanada"), f=f))[ok].dropna()
    rows = []
    for lv in ("alta", "baja"):
        for sl in ("empinada", "aplanada"):
            q = ((d.level == lv) & (d.slope == sl)).astype(float)
            x = d.f[q == 1]
            row = dict(level=lv, slope=sl, days=int(q.sum()), mean_bp=float(x.mean()) if len(x) else np.nan,
                       hit=float((x > 0).mean()) if len(x) else np.nan, t_hac=np.nan)
            if len(x) >= 15:
                # error HAC sobre la muestra completa: respeta el solapamiento de ventanas
                r = sm.OLS(d.f, np.column_stack([q, 1 - q])).fit(cov_type="HAC", cov_kwds={"maxlags": fwd})
                row["t_hac"] = float(r.tvalues.iloc[0])
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------- prueba de fuga
class ReferenceMonthCalendar(ReleaseCalendar):
    """Versión DELIBERADAMENTE incorrecta: el IPC y el REM se conocen al empezar su mes de referencia.

    Existe sólo para medir cuánto poder predictivo fantasma aparece con ese error de alineamiento.
    """

    def available_from(self, indicator: str, ref: pd.Period) -> pd.Timestamp:
        return self.cal.adjust(ref.to_timestamp())
