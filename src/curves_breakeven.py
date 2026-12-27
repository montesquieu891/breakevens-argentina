"""TIR, duración, curvas y breakevens mensuales con el rezago real del CER.

Alineamiento temporal (el corazón del módulo)
---------------------------------------------
* Un pago CER en T usa el CER de T − 10 días hábiles.
* El CER del 16/(m+1) al 15/(m+2) devenga el IPC del mes m.
* Entonces la inflación del mes m se "compra" con pagos entre dos fechas T(m−1) y T(m), donde
  T(m) es la fecha de pago cuyo fijado es el 15/(m+2). El rezago efectivo es de unos 45-60 días.
* Al cierre de t el CER ya está publicado hasta una fecha K. Lo devengado hasta K es dato, no
  expectativa: la curva real se ajusta sólo sobre el tramo posterior a K. Así el carry de
  inflación ya conocida no contamina el tramo corto.

Reloj CER
---------
Entre dos fechas de pago T(m−1) y T(m) hay de 26 a 34 días corridos (feriados, fines de semana),
pero la inflación que se devenga es siempre la de un mes. Medir en días corridos produce un serrucho
espurio de ±0,2 pp. Por eso el devengamiento se mide en `v`, meses de CER desde K divididos por 12
(cada ventana 16→15 vale 1/12). Sea N = −ln DF nominal, τ_K la fecha de pago asociada a K y R(v) la
curva real a partir de K. El índice implícito es
    ln[CER*(v)/CER(K)] = L(v) = N(τ_K + v) − N(τ_K) − R(v)
y cada bono se valúa exacto en su fecha de pago verdadera: P·CER0/CER(K) = Σ c·DF_N(T)·e^{L(v)}.
Para el mes m, entre v−1/12 y v, la relación de Fisher compuesta es
    1 + π_m = exp[ΔN] / exp[ΔR] = (1 + i_m) / (1 + r_m).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import brentq

from .conventions import CER_LAG_BD, MarketCalendar, cer_window, days_30_360

NS_LAMBDA = 0.35           # años; fijo a priori para que la forma no salte de un día a otro
MIN_DAYS_CURVE = 12        # papeles más cortos: el precio es ruido de caja
MAX_YEARS_FIXED = 2.2
CER_OVERHANG = 0.60         # la curva real usa CER hasta 0,6 años más allá del último nodo nominal
NODES = 6                  # meses de IPC del agregado


# ------------------------------------------------------------- flujos
def final_value(r) -> float:
    """Pago final de una LECAP/BONCAP por VN 100: capitaliza la TEM en base 30/360."""
    return 100.0 * (1 + r["tem_pct"] / 100) ** (days_30_360(r["issue"], r["maturity"]) / 30)


def cashflows(r, settle: pd.Timestamp, cal: MarketCalendar) -> tuple[list[pd.Timestamp], np.ndarray]:
    """Flujos pendientes por VN 100 original. Los CER se expresan en capital sin ajustar (reales)."""
    if r["leg"] == "FIXED":
        return [cal.adjust(r["maturity"])], np.array([final_value(r)])
    if not r["coupon_pct"]:
        return [cal.adjust(r["maturity"])], np.array([100.0])
    # cupón semestral 30/360 con amortización en cuotas iguales
    sched, d = [], r["maturity"]
    while d > r["issue"]:
        sched.append(d)
        d = r["maturity"] - pd.DateOffset(months=6 * len(sched))
    sched = sched[::-1]
    first = r["amort_first"] if pd.notna(r["amort_first"]) else r["maturity"]
    resid, dates, cf = 100.0, [], []
    for d in sched:
        am = 100.0 / r["amort_n"] if d >= first else 0.0
        pay = cal.adjust(d)
        if pay > settle:
            dates.append(pay)
            cf.append(resid * r["coupon_pct"] / 200 + am)
        resid -= am
    return dates, np.array(cf)


def ytm(price: float, tau: np.ndarray, cf: np.ndarray) -> float:
    """TIR efectiva anual (act/365) exacta."""
    tau, cf = np.asarray(tau, float), np.asarray(cf, float)
    if len(cf) == 1:
        return float((cf[0] / price) ** (1 / tau[0]) - 1)
    f = lambda y: np.sum(cf * (1 + y) ** -tau) - price  # noqa: E731
    if f(-0.95) * f(50.0) > 0:
        return float("nan")            # precio incompatible con el flujo: el papel se descarta ese día
    return float(brentq(f, -0.95, 50.0, xtol=1e-13))


def modified_duration(y: float, tau: np.ndarray, cf: np.ndarray) -> float:
    """Duración modificada: −(dP/dy)/P."""
    pv = np.asarray(cf, float) * (1 + y) ** -np.asarray(tau, float)
    return float(np.sum(pv * tau) / np.sum(pv) / (1 + y))


# ---------------------------------------------------------------- CER
def extend_cer(cer: pd.Series, monthly_pct: pd.Series) -> pd.Series:
    """Prolonga el CER con una senda de IPC según la fórmula del BCRA.

    El factor diario es (1+π_m)^(1/n), con n = días corridos entre el 16/(m+1) y el 15/(m+2).
    """
    parts = [cer]
    last = float(cer.iloc[-1])
    for ref, pi in monthly_pct.items():
        a, b = cer_window(ref)
        if b <= parts[-1].index[-1]:
            continue
        if a != parts[-1].index[-1]:
            raise ValueError(f"La senda de IPC no empalma con el CER: {a:%F} vs {parts[-1].index[-1]:%F}")
        days = pd.date_range(a + pd.Timedelta(days=1), b)
        seg = last * (1 + pi / 100) ** (np.arange(1, len(days) + 1) / len(days))
        parts.append(pd.Series(seg, index=days))
        last = float(seg[-1])
    return pd.concat(parts)


def pay_date_for_fixing(d: pd.Timestamp, cal: MarketCalendar) -> pd.Timestamp:
    """Fecha de pago cuyo fijado CER es `d`. Si `d` cae en inhábil se traslada en días corridos."""
    base = pd.Timestamp(d)
    while not cal.is_bd(base):
        base -= pd.Timedelta(days=1)
    return cal.add_bd(base, CER_LAG_BD) + (pd.Timestamp(d) - base)


def cer_clock(d: pd.Timestamp, K: pd.Timestamp) -> float:
    """Años de devengamiento CER entre K (un día 15) y d: cada ventana 16→15 pesa 1/12."""
    d = pd.Timestamp(d)
    a, k = pd.Timestamp(K), 0
    b = a + pd.DateOffset(months=1)
    while d > b:
        a, b, k = b, b + pd.DateOffset(months=1), k + 1
    return (k + (d - a).days / (b - a).days) / 12.0


# -------------------------------------------------------------- bases
class NelsonSiegel:
    """−ln DF(x) = B(x)·θ con forward instantáneo de Nelson-Siegel."""

    name = "nelson_siegel"

    def __init__(self, x_max: float, lam: float = NS_LAMBDA):
        self.lam = lam
        self.penalty = np.diag([0.0, 2e-3, 2e-3])

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        e = np.exp(-x / self.lam)
        return np.column_stack([x, self.lam * (1 - e), self.lam * (1 - e) - x * e])

    def forward(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        e = np.exp(-x / self.lam)
        return np.column_stack([np.ones_like(x), e, x / self.lam * e])


class PenalizedSpline:
    """Forward como spline cúbico con castigo a la pendiente y la curvatura (evita oscilaciones)."""

    name = "penalized_spline"

    def __init__(self, x_max: float, n_int: int = 6, slope_pen: float = 0.02, curv_pen: float = 0.6):
        k = 3
        q = np.linspace(0, 1, n_int + 2)[1:-1] ** 1.5 * x_max       # más nudos en el tramo corto
        t = np.r_[[0.0] * (k + 1), q, [x_max] * (k + 1)]
        n = len(t) - k - 1
        self._x_max = x_max
        self._f = BSpline(t, np.eye(n), k, extrapolate=True)
        self._F = self._f.antiderivative()
        d1, d2 = np.diff(np.eye(n), axis=0), np.diff(np.eye(n), 2, axis=0)
        self.penalty = slope_pen * d1.T @ d1 + curv_pen * d2.T @ d2

    def __call__(self, x):
        x = np.atleast_1d(np.asarray(x, float))
        inside = np.minimum(x, self._x_max)
        # más allá del último nudo: forward plano
        return self._F(inside) - self._F(0.0) + (x - inside)[:, None] * self._f(self._x_max)

    def forward(self, x):
        return self._f(np.minimum(np.atleast_1d(np.asarray(x, float)), self._x_max))


BASES = {"nelson_siegel": NelsonSiegel, "penalized_spline": PenalizedSpline}


@dataclass
class CurveFit:
    basis: object
    theta: np.ndarray
    x_max: float
    residual_bp: pd.Series        # error de precio, pb
    used: pd.Series               # False = atípico descartado

    def logdf(self, x) -> np.ndarray:
        """−ln DF(x)."""
        return self.basis(x) @ self.theta

    def forward(self, x) -> np.ndarray:
        return self.basis.forward(x) @ self.theta

    @property
    def rmse_bp(self) -> float:
        return float(np.sqrt(np.mean(self.residual_bp[self.used] ** 2)))


def fit_curve(tickers, X: np.ndarray, CF: np.ndarray, price: np.ndarray, dur: np.ndarray,
              fixed_pv: np.ndarray, basis, x_max: float) -> CurveFit:
    """Gauss-Newton robusto (Huber) sobre errores de PRECIO.

    X, CF: tiempos y flujos (n papeles × m flujos, con relleno de ceros). fixed_pv: valor presente
    de flujos ya conocidos. Un precio cuyo residuo supera 6 sigmas y 60 pb no participa del ajuste.
    """
    n, m = X.shape
    B = basis(X.ravel()).reshape(n, m, -1)
    p = B.shape[2]
    sigma = np.sqrt(0.0010 ** 2 + (0.0040 * dur) ** 2)      # ruido de punta + ruido de tasa
    theta = np.zeros(p)
    theta[: 1 if isinstance(basis, NelsonSiegel) else p] = 0.25
    keep, w = np.ones(n, bool), np.ones(n)
    for it in range(14):
        disc = CF * np.exp(-(B @ theta))
        pv = disc.sum(1) + fixed_pv
        e = (price - pv) / price
        J = -(disc[:, :, None] * B).sum(1) / price[:, None]
        z = e / sigma
        if it >= 3:
            # la escala usa TODOS los papeles: si se midiera sólo sobre los retenidos podría colapsar
            s = max(1.0, 1.4826 * np.median(np.abs(z)))
            w = np.where(np.abs(z) <= 1.5 * s, 1.0, 1.5 * s / np.maximum(np.abs(z), 1e-12))
            if it >= 6:
                keep = ~((np.abs(z) > 6 * s) & (np.abs(e) > 0.006))
        W = w * keep / sigma ** 2
        A = J.T @ (W[:, None] * J) + basis.penalty * 1e2
        step = np.linalg.solve(A + 1e-9 * np.eye(p), J.T @ (W * e) - basis.penalty @ theta * 1e2)
        theta = theta + step
        if it > 8 and np.max(np.abs(step)) < 1e-9:
            break
    pv = (CF * np.exp(-(B @ theta))).sum(1) + fixed_pv
    idx = pd.Index(tickers)
    return CurveFit(basis, theta, x_max, pd.Series((price - pv) / price * 1e4, idx), pd.Series(keep, idx))


# ----------------------------------------------------------- foto diaria
@dataclass
class Snapshot:
    date: pd.Timestamp
    settle: pd.Timestamp
    cer_known: pd.Timestamp          # K
    first_month: pd.Period           # primer IPC no publicado
    nominal: CurveFit
    real: CurveFit
    tau_k: float
    table: pd.DataFrame              # analítica por papel
    nodes: pd.DataFrame              # breakeven por mes de IPC

    def log_index(self, v) -> np.ndarray:
        """L(v) = ln CER implícito(v) / CER(K)."""
        v = np.atleast_1d(np.asarray(v, float))
        return self.nominal.logdf(self.tau_k + v) - self.nominal.logdf(self.tau_k) - self.real.logdf(v)


@lru_cache(maxsize=None)
def _yr(a: pd.Timestamp, b: pd.Timestamp) -> float:
    return (b - a).days / 365.0


def base_cer(md) -> dict:
    out = {}
    for tk, r in md.instruments[md.instruments["leg"] == "CER"].iterrows():
        fix = md.calendar.cer_fixing(r["issue"])
        if fix <= md.cer.index[-1]:
            out[tk] = float(md.cer.loc[fix])
    return out


def snapshot(md, t, method: str = "nelson_siegel", cer0: dict | None = None, months: int = 12) -> Snapshot | None:
    """Curvas y breakevens al cierre de t usando exclusivamente información disponible en t."""
    t = pd.Timestamp(t)
    cal = md.calendar
    cer0 = cer0 or base_cer(md)
    s = cal.settle(t)
    known = md.releases.latest_available("IPC", t)
    K = cer_window(known)[1]
    cer_k = float(md.cer.loc[K])
    t_k = pay_date_for_fixing(K, cal)
    tau_k = _yr(s, t_k)
    px, vol = md.prices.loc[t], md.volume.loc[t]
    rows, flows = [], {}
    for tk, r in md.instruments.iterrows():
        p = px.get(tk, np.nan)
        if not (p > 0) or vol.get(tk, 0) <= 0 or cal.adjust(r["maturity"]) <= s:
            continue
        dates, cf = cashflows(r, s, cal)
        # BYMA reescala la historia de los bonos con cupón/amortización en cada pago. Su precio sólo es
        # comparable con el flujo después del último pago; antes de esa fecha se omiten.
        if r["coupon_pct"] and cashflows(r, md.prices.index[-1], cal)[0] != dates:
            continue
        tau = np.array([_yr(s, d) for d in dates])
        vt = 1.0
        if r["leg"] == "CER":
            if tk not in cer0:
                continue
            fix_s = cal.cer_fixing(s)
            vt = float(md.cer.loc[min(fix_s, K)]) / cer0[tk]
        y = ytm(p / vt, tau, cf)
        if not np.isfinite(y):
            continue
        rows.append(dict(ticker=tk, leg=r["leg"], kind=r["kind"], maturity=r["maturity"], price=p,
                         days=(dates[-1] - s).days, tir=y, tem=(1 + y) ** (1 / 12) - 1,
                         md=modified_duration(y, tau, cf), tech_value=vt * 100 if r["leg"] == "CER" else np.nan,
                         volume=vol.get(tk, 0.0)))
        flows[tk] = (dates, tau, cf)
    if not rows:
        return None
    tab = pd.DataFrame(rows).set_index("ticker")

    # --- curva nominal
    fx = tab[(tab.leg == "FIXED") & (tab.days >= MIN_DAYS_CURVE) & (tab.days <= 365 * MAX_YEARS_FIXED)]
    if len(fx) < 5:
        return None
    X = np.array([[flows[k][1][-1]] for k in fx.index])
    CF = np.array([[flows[k][2][-1]] for k in fx.index])
    basis = BASES[method]
    xm = float(X.max())
    nom = fit_curve(fx.index, X, CF, fx.price.to_numpy(), X[:, 0], np.zeros(len(fx)), basis(xm), xm)

    # --- curva real, a partir de K y en reloj CER
    ce = tab[(tab.leg == "CER") & (tab.kind != "BONCER_CUPON") & (tab.days <= 365 * (nom.x_max + CER_OVERHANG))]
    ce = ce[[cer_clock(cal.cer_fixing(flows[k][0][-1]), K) > 0.03 if flows[k][1][-1] > tau_k else False
             for k in ce.index]]
    if len(ce) < 5:
        return None
    m = max(len(flows[k][0]) for k in ce.index)
    X, CF = np.zeros((len(ce), m)), np.zeros((len(ce), m))
    fixed, dur = np.zeros(len(ce)), np.zeros(len(ce))
    n_k = float(nom.logdf(tau_k)[0])
    for i, k in enumerate(ce.index):
        for j, (d, x, c) in enumerate(zip(*flows[k])):
            fix, n_x = cal.cer_fixing(d), float(nom.logdf(x)[0])
            if fix <= K:             # fijado con CER ya publicado: es un flujo nominal
                fixed[i] += c * float(md.cer.loc[fix]) / cer_k * np.exp(-n_x)
            else:
                v = cer_clock(fix, K)
                X[i, j] = v
                CF[i, j] = c * np.exp(-n_x + float(nom.logdf(tau_k + v)[0]) - n_k)
        dur[i] = np.sum(X[i] * CF[i]) / max(CF[i].sum(), 1e-9)
    price = ce.price.to_numpy() * np.array([cer0[k] for k in ce.index]) / cer_k
    xm = float(X.max())
    real = fit_curve(ce.index, X, CF, price, np.maximum(dur, 0.05), fixed, basis(xm), xm)

    # --- nodos: un mes de IPC por fila
    first = known + 1
    out = []
    v = np.arange(months + 1) / 12.0
    dn = np.diff(nom.logdf(tau_k + v))
    dr = np.diff(real.logdf(v))
    for k, ref in enumerate(pd.period_range(first, periods=months, freq="M")):
        d_a, d_b = cer_window(ref)
        out.append(dict(ipc_month=ref, cer_from=d_a + pd.Timedelta(days=1), cer_to=d_b,
                        pay_date=pay_date_for_fixing(d_b, cal), tau=tau_k + v[k + 1],
                        nominal_pct=100 * np.expm1(dn[k]), real_pct=100 * np.expm1(dr[k]),
                        breakeven_pct=100 * np.expm1(dn[k] - dr[k]),
                        extrapolated=bool(tau_k + v[k + 1] > nom.x_max + 10 / 365 or v[k + 1] > real.x_max + 10 / 365)))
    tab["residual_bp"] = pd.concat([nom.residual_bp, real.residual_bp])
    tab["used"] = pd.concat([nom.used, real.used])
    return Snapshot(t, s, K, first, nom, real, tau_k, tab, pd.DataFrame(out).set_index("ipc_month"))


def build_history(md, method: str = "nelson_siegel", start=None) -> dict[pd.Timestamp, Snapshot]:
    cer0 = base_cer(md)
    days = md.prices.index if start is None else md.prices.loc[start:].index
    out = {}
    for t in days:
        snap = snapshot(md, t, method, cer0)
        if snap is not None:
            out[t] = snap
    return out
