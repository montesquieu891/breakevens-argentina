"""Lámina editorial de cuatro bloques. Los títulos y conclusiones salen de los datos, no están fijos."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.text import Text  # noqa: E402

BG = "#0b1116"
CYAN, CORAL = "#1fa99f", "#e8604f"            # marcas (validadas para daltonismo sobre el fondo)
CYAN_T, CORAL_T = "#54d1c7", "#ff8d7d"        # los mismos tonos, aclarados para texto
INK, INK2, INK3 = "#f1f5f7", "#b4c0c8", "#8b99a3"
GRID, REMC = "#1b252d", "#9fb0bb"
WIDTH, HEIGHT = 14.0, 20.0                   # pulgadas
GRID_TOP, GRID_BOTTOM = 4.25, 16.95          # zona de paneles, en pulgadas desde arriba
MES = "ene feb mar abr may jun jul ago sep oct nov dic".split()
FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"


# ----------------------------------------------------------- utilidades
def es(x: float, n: int = 2, sign: bool = False) -> str:
    """Número en formato argentino: coma decimal y signo menos tipográfico."""
    if x is None or not np.isfinite(x):
        return "s/d"
    x = round(float(x), n) + 0.0
    s = f"{x:+,.{n}f}" if sign else f"{x:,.{n}f}"
    return s.replace(",", "\u0001").replace(".", ",").replace("\u0001", ".").replace("-", "−")


def mes(p, year: bool = True) -> str:
    p = pd.Period(p, "M")
    return f"{MES[p.month - 1]}-{p.year % 100:02d}" if year else MES[p.month - 1]


def fecha(d) -> str:
    d = pd.Timestamp(d)
    return f"{d.day} {MES[d.month - 1]} {d.year}"


def contrast(a: str, b: str) -> float:
    """Relación de contraste WCAG."""
    def lum(c):
        v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in to_rgb(c)]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _fonts() -> str:
    for f in FONTS.glob("*.otf"):
        fm.fontManager.addfont(str(f))
    return "Inter" if any(f.name == "Inter" for f in fm.fontManager.ttflist) else "DejaVu Sans"


def _dense(p: np.ndarray, step: float = 4.0) -> np.ndarray:
    """Puntos cada `step` píxeles a lo largo de la línea, para que un tramo vertical también cuente."""
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, int(np.hypot(*(b - a)) // step))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.vstack(out)


def place(ax, x, y, text, offsets, avoid=(), pad: float = 3.0, leader: bool = False, **kw):
    """Escribe en el primer desplazamiento (en puntos) que no pisa otros textos, puntos de datos ni el borde."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    others = [Text.get_window_extent(t, r).padded(pad) for t in ax.texts if t.get_text()]
    pts = np.vstack([_dense(ax.transData.transform(np.column_stack(a))) for a in avoid]) if len(avoid) else np.empty((0, 2))
    box = ax.get_window_extent(r)
    best, best_cost = None, np.inf
    for dx, dy in offsets:
        ha = "left" if dx > 0 else "right" if dx < 0 else "center"
        va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
        t = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                        arrowprops=dict(arrowstyle="-", color=INK3, lw=0.7, shrinkA=1, shrinkB=3) if leader else None, **kw)
        t.update_positions(r)                  # sin esto la caja corresponde a una posición vieja
        b = Text.get_window_extent(t, r).padded(pad)
        cost = 50 * sum(b.overlaps(o) for o in others)
        cost += int(((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1) & (pts[:, 1] > b.y0) & (pts[:, 1] < b.y1)).sum()) if len(pts) else 0
        cost += 200 * (b.x0 < box.x0 - 2 or b.x1 > box.x1 + 2 or b.y0 < box.y0 - 2 or b.y1 > box.y1 + 2)
        if cost < best_cost:
            if best is not None:
                best.remove()
            best, best_cost = t, cost
        else:
            t.remove()
        if best_cost == 0:
            break
    return best


def spread(ys: list[float], gap: float) -> list[float]:
    """Separa posiciones verticales al mínimo `gap` conservando el orden y el centro de cada grupo."""
    order = np.argsort(ys)
    groups = [[ys[i], 1, ys[i]] for i in order]              # centro, tamaño, suma
    k = 0
    while k < len(groups) - 1:
        a, b = groups[k], groups[k + 1]
        if b[0] - a[0] < gap * (a[1] + b[1]) / 2:
            s, n = a[2] + b[2], a[1] + b[1]
            groups[k: k + 2] = [[s / n, n, s]]
            k = max(k - 1, 0)
        else:
            k += 1
    out, pos = np.empty(len(ys)), []
    for c, n, _ in groups:
        pos += [c + gap * (j - (n - 1) / 2) for j in range(n)]
    out[order] = pos
    return out.tolist()


def audit(fig) -> dict:
    """Control automático: textos recortados, solapados o con contraste menor a 4,5:1."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    hidden = {id(t) for a in fig.axes if not a.axison for t in a.get_xticklabels() + a.get_yticklabels()}
    items = []
    for t in fig.findobj(Text):
        if id(t) not in hidden and t.get_visible() and t.get_text().strip() and (t.axes is None or t.axes.get_visible()):
            b = Text.get_window_extent(t, r)
            if b.width > 1 and b.height > 1:
                items.append((t, b))
    # las marcas de eje fuera del rango existen como objetos, pero no se dibujan
    drawn = []
    for t, b in items:
        ax = next((a for a in fig.axes if t in a.get_xticklabels() + a.get_yticklabels()), None)
        if ax is not None:
            w = ax.get_window_extent(r)
            if b.x0 > w.x1 + 4 or b.y0 > w.y1 + 4 or (b.x0 + b.x1) / 2 < w.x0 - 80 or b.y1 < w.y0 - 60:
                continue
            if t in ax.get_xticklabels() and not (w.x0 - 2 <= (b.x0 + b.x1) / 2 <= w.x1 + 2):
                continue
            if t in ax.get_yticklabels() and not (w.y0 - 2 <= (b.y0 + b.y1) / 2 <= w.y1 + 2):
                continue
        drawn.append((t, b))
    issues = []
    for t, b in drawn:
        s = t.get_text().replace("\n", " ")[:40]
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W or b.y1 > H:
            issues.append(f"recorte: {s}")
        c = contrast(t.get_color(), BG)
        if c < 4.5:
            issues.append(f"contraste {c:.1f}: {s}")
    for (a, ba), (b, bb) in combinations(drawn, 2):
        w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
        h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
        if w > 1.5 and h > 1.5:
            issues.append(f"solape: {a.get_text()[:28]!r} / {b.get_text()[:28]!r}")
    sizes = [t.get_fontsize() for t, _ in drawn]
    return dict(texts=len(drawn), min_font_pt=float(min(sizes)), issues=issues)


def wrap(fig, s: str, width_frac: float, size: float, weight="regular") -> str:
    """Corta el texto midiendo el ancho real de la tipografía, no contando caracteres."""
    r = fig.canvas.get_renderer()
    W = fig.canvas.get_width_height()[0] * width_frac
    probe = fig.text(0, 0, "", size=size, weight=weight)
    lines, cur = [], ""
    for word in s.split():
        probe.set_text(f"{cur} {word}".strip())
        if cur and probe.get_window_extent(r).width > W:
            lines.append(cur)
            cur = word
        else:
            cur = probe.get_text()
    probe.remove()
    return "\n".join([*lines, cur])


# ------------------------------------------------------------- textos
def headline(s: dict) -> tuple[str, str]:
    m = s["market"]
    z, gap, be, rem = m["z"], m["gap_pp"], m["breakeven_6m_monthly_pct"], m["rem_6m_monthly_pct"]
    fuerza = "apenas" if abs(z) < 1 else "claramente" if abs(z) < 2 else "muy"
    if m["verdict"] == "neutral":
        h = "Mercado y consenso esperan casi la misma inflación: no hay ventaja en elegir bando"
    elif m["verdict"] == "cer_barato":
        h = f"El mercado descuenta menos inflación que el REM: el CER está {fuerza} barato"
    else:
        h = f"El mercado descuenta más inflación que el REM: la tasa fija está {fuerza} barata"
    p = m["position"]
    pos = ("mitad CER y mitad tasa fija" if p == 0 else f"{round(50 + 50 * p)}% CER y {round(50 - 50 * p)}% tasa fija")
    d = (f"La curva implica {es(be)}% mensual promedio para los próximos seis IPC contra {es(rem)}% del REM: "
         f"{es(gap, 2, True)} pp, {es(abs(z), 1)} desvíos del diferencial histórico. La regla sistemática queda en {pos}.")
    return h, d


def _runs(nodes: pd.DataFrame, label: str) -> str:
    """Tramos consecutivos con la misma etiqueta: 'dic-26 a ene-27 y mar-27'."""
    idx, out = [i for i, v in enumerate(nodes["label"]) if v == label], []
    for i in idx:
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    names = [mes(nodes.index[i]) for i in range(len(nodes))]
    return " y ".join(names[a] if a == b else f"{names[a]} a {names[b]}" for a, b in out)


def sub_main(nodes: pd.DataFrame) -> str:
    c, f = _runs(nodes, "CER barato"), _runs(nodes, "Tasa fija barata")
    if c and f:
        return f"Cobertura CER conviene en {c}; tasa fija compensa mejor en {f}"
    if c:
        return f"El breakeven queda por debajo del REM en {c}: la cobertura CER sale barata"
    if f:
        return f"El breakeven queda por encima del REM en {f}: la tasa fija compensa mejor"
    return "Ningún mes se aparta más de 0,05 pp del REM: sin ventaja relativa"


def sub_trade(s: dict) -> str:
    m = s["backtest"]["metrics"]
    a = m["tactica"]["neto_5pb"]
    lo, hi = a["alpha_sharpe_ci90"]
    best = m["pasiva_cer"]["neto_5pb"]["total_return"] > a["total_return"]
    t = f"La táctica {'sumó' if a['alpha_total_pp'] >= 0 else 'restó'} {es(abs(a['alpha_total_pp']), 1)} pp contra 50/50, neto de 5 pb"
    t += ", sin significancia estadística" if lo <= 0 <= hi else ", con significancia al 90%"
    return t + ("; quedarse en CER rindió más" if best else "; le ganó también a las dos tenencias pasivas")


# ------------------------------------------------------------- lámina
def _style(ax, grid="y"):
    ax.set_facecolor(BG)
    for k in ax.spines.values():
        k.set_visible(False)
    ax.tick_params(length=0, labelsize=9.5, colors=INK3, pad=5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.9)
    ax.set_axisbelow(True)


def Y(inch: float) -> float:
    """Pulgadas desde el borde superior → coordenada vertical de figura."""
    return 1 - inch / HEIGHT


def _title(fig, ax, inch: float, title: str, sub: str, width: float):
    x = ax.get_position().x0
    fig.text(x, Y(inch), title, size=15, weight="bold", color=INK, va="top")
    fig.text(x, Y(inch + 0.31), wrap(fig, sub, width, 11), size=11, color=INK2, va="top", linespacing=1.35)


def _quarters(ax, a, b):
    """Marcas trimestrales sólo dentro del rango con datos."""
    t = [d for d in pd.date_range(a, b, freq="MS") if d.month % 3 == 1]
    ax.set_xticks([mdates.date2num(d) for d in t], [mes(d.to_period("M")) for d in t])


def panel_main(fig, ax, ag, nodes: pd.DataFrame):
    x = np.arange(len(nodes))
    tone = [REMC if v == "En línea" else CYAN if v == "CER barato" else CORAL for v in nodes["label"]]
    be, rem, gap = (nodes[c].to_numpy(float) for c in ("breakeven_pct", "rem_median_pct", "gap_pp"))
    ax.set_xlim(-0.55, len(x) - 0.62)
    lo = min(nodes["f10"].min(), be.min(), rem.min())
    hi = max(nodes["f90"].max(), be.max(), rem.max())
    ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.16 * (hi - lo))
    ax.fill_between(x, nodes["f10"], nodes["f90"], color=REMC, alpha=0.11, lw=0)
    ax.fill_between(x, nodes["f25"], nodes["f75"], color=REMC, alpha=0.15, lw=0)
    ax.vlines(x, np.minimum(be, rem), np.maximum(be, rem), color=tone, lw=5, alpha=0.9)
    ax.plot(x, rem, color=REMC, lw=2, marker="o", ms=6, mec=BG, mew=1.5)
    ax.plot(x, be, color=INK, lw=2.6, zorder=4)
    ax.scatter(x, be, s=95, c=tone, edgecolors=BG, linewidths=2, zorder=5)
    _style(ax)
    ax.set_xticks(x, [])
    ax.yaxis.set_major_formatter(lambda v, _: f"{es(v, 1)}%")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    fig.canvas.draw()
    avoid = [(np.linspace(0, len(x) - 1, 200), np.interp(np.linspace(0, len(x) - 1, 200), x, v)) for v in (be, rem)]
    for i in x:
        up = be[i] >= rem[i]
        place(ax, i, be[i], f"{es(be[i])}%", [(0, 9 if up else -9), (0, -9 if up else 9), (12, 9), (-12, 9), (12, -9), (-12, -9)],
              avoid, size=11, weight="semibold", color=INK)
    xr = len(x) - 1
    ends = [be[-1], rem[-1], nodes["f90"].iloc[-1], nodes["f10"].iloc[-1]]
    labs = [("Breakeven de mercado", INK, "semibold", 11), ("Mediana del REM", REMC, "semibold", 11),
            ("P90 del abanico", INK3, "regular", 9.5), ("P10 del abanico", INK3, "regular", 9.5)]
    px = ax.transData.transform([(0, v) for v in ends])[:, 1]
    adj = spread(px.tolist(), 20 * fig.dpi / 100)
    ys = ax.transData.inverted().transform([(0, v) for v in adj])[:, 1]
    for (t, c, w, sz), y0, y1 in zip(labs, ends, ys):
        ax.plot([xr + 0.12, xr + 0.41], [y0, y1], color=INK3, lw=0.7, clip_on=False)
        ax.text(xr + 0.45, y1, t, color=c, weight=w, size=sz, va="center", clip_on=False)
    # --- desvío
    ag.set_xlim(ax.get_xlim())
    m = max(0.12, np.abs(gap).max())
    ag.set_ylim(-2.25 * m if gap.min() < -0.5 * m else -0.9 * m, 2.0 * m if gap.max() > 0.5 * m else 0.9 * m)
    ag.axhline(0, color=INK3, lw=1)
    ag.vlines(x, 0, gap, color=tone, lw=3)
    ag.scatter(x, gap, s=85, c=tone, edgecolors=BG, linewidths=1.5, zorder=3)
    _style(ag, None)
    ag.set_yticks([])
    ag.set_xticks(x, [f"IPC {mes(p)}" for p in nodes.index], size=10.5, color=INK2)
    for i, (g, l) in enumerate(zip(gap, nodes["label"])):
        c = INK2 if l == "En línea" else CYAN_T if g < 0 else CORAL_T
        ag.annotate(f"{es(g, 2, True)} pp\n{l}", (i, g), xytext=(0, 8 if g >= 0 else -8), textcoords="offset points",
                    ha="center", va="bottom" if g >= 0 else "top", size=9.8, weight="semibold", color=c, linespacing=1.25)
    ag.text(xr + 0.45, 0, "Desvío contra\nel REM, en pp", color=INK3, size=9.5, va="center", clip_on=False, linespacing=1.3)


def panel_z(fig, ax, hist: pd.DataFrame, ev: pd.DataFrame):
    z = hist["z"].dropna()
    ax.set_xlim(z.index[0] - pd.Timedelta(days=4), z.index[-1] + pd.Timedelta(days=6))
    m = max(3.2, z.abs().max() * 1.42)
    ax.set_ylim(-m, m)
    ax.fill_between(z.index, 0, z.where(z > 0, 0), color=CORAL, alpha=0.55, lw=0)
    ax.fill_between(z.index, 0, z.where(z < 0, 0), color=CYAN, alpha=0.55, lw=0)
    ax.plot(z.index, z, color=INK, lw=1.3)
    _style(ax)
    ax.axhline(0, color=INK3, lw=1)
    ax.yaxis.set_major_formatter(lambda v, _: es(v, 0, True) if v else "0")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1 if m < 4.6 else 2))
    _quarters(ax, z.index[0], z.index[-1])
    ax.text(0.012, 0.975, "Mercado por encima del REM → tasa fija barata", transform=ax.transAxes, color=CORAL_T, size=9.8, weight="semibold", va="top")
    ax.text(0.012, 0.025, "Mercado por debajo del REM → CER barato", transform=ax.transAxes, color=CYAN_T, size=9.8, weight="semibold", va="bottom")
    fig.canvas.draw()
    line = [(mdates.date2num(z.index), z.to_numpy())]
    # valor actual primero: tiene prioridad de lugar
    ax.scatter([z.index[-1]], [z.iloc[-1]], s=120, color=CORAL if z.iloc[-1] > 0 else CYAN, edgecolors=INK, linewidths=1.8, zorder=6)
    ax.annotate(f"Hoy\n{es(z.iloc[-1], 2, True)}", (z.index[-1], z.iloc[-1]), xytext=(11, 0), textcoords="offset points", annotation_clip=False,
                va="center", ha="left", size=13, weight="bold", color=INK, linespacing=1.15)
    led = ev[ev["market_led"] & ev["before"].isin(z.index)].copy()
    led["mag"] = led["revision_pp"].abs()
    for r in led.itertuples():
        up = r.revision_pp > 0
        ax.scatter([r.before], [z[r.before]], marker="^" if up else "v", s=52, color=INK, edgecolors=BG, linewidths=1.1, zorder=5)
    # se rotulan las mayores en cada sentido, y sólo si el desvío previo era distinguible de cero
    vis = led[led["z_before"].abs() >= 0.3]
    pick = pd.concat([vis[vis.revision_pp > 0].nlargest(3, "mag"), vis[vis.revision_pp < 0].nlargest(2, "mag")])
    cand = [(dx, dy) for dy in (22, 36, 50, 66, 82) for dx in (0, 22, -22, 46, -46)]
    for r in pick.sort_values("before").itertuples():
        up = r.revision_pp > 0
        s = 1 if up else -1
        place(ax, mdates.date2num(r.before), z[r.before],
              f"{'Anticipó aceleración' if up else 'Anticipó desinflación'}\nREM {mes(r.survey)}: {es(r.revision_pp, 2, True)} pp",
              [(dx, dy * s) for dx, dy in cand] + [(dx, -dy * s) for dx, dy in cand],
              line, leader=True, size=8.8, color=INK2, linespacing=1.25,
              bbox=dict(fc=BG, ec="none", pad=1.5))
    ax.text(0.988, 0.025, "▲ ▼  revisión del REM que el mercado anticipó", transform=ax.transAxes, ha="right", va="bottom", size=8.8, color=INK3)


def panel_quad(fig, ax, q: pd.DataFrame, now: tuple[str, str] | None):
    """Barras horizontales: retorno posterior del CER sobre tasa fija por estado de expectativas."""
    q = q.sort_values("mean_bp", ascending=True, na_position="first").reset_index(drop=True)
    v = q["mean_bp"].fillna(0)
    m = max(8.0, v.abs().max())
    left = max(0.0, -v.min()) * 1.05
    ax.set_xlim(-left - 0.01 * m, -left - 0.01 * m + 2.35 * m)
    ax.set_ylim(-0.95, len(q) - 0.35)
    ax.barh(q.index, v, height=0.26, color=[CYAN if k >= 0 else CORAL for k in v])
    _style(ax, None)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.vlines(np.zeros(len(q)), q.index - 0.2, q.index + 0.2, color=INK3, lw=1.2)
    for i, r in q.iterrows():
        here = now == (r.level, r.slope)
        ax.annotate(f"Inflación {r.level}, curva {r.slope}" + ("  ◂ hoy" if here else ""), (ax.get_xlim()[0], i), xytext=(0, 16),
                    textcoords="offset points", size=10.3, weight="bold" if here else "medium", color=INK if here else INK2, va="center")
        n = "sin casos" if not r.days else f"{es(r.mean_bp, 0, True)} pb  (t {es(r.t_hac, 1)}; {int(r.days)} ruedas)"
        ax.annotate(n, (max(v[i], 0), i), xytext=(7, 0), textcoords="offset points", ha="left",
                    va="center", size=9.8, color=INK2)


    ax.text(0, 0, "Nivel y pendiente implícitos contra su mediana del último año.\nRetorno de las 5 ruedas posteriores a operar.", transform=ax.transAxes,
            size=8.8, color=INK3, va="bottom", linespacing=1.35)


def panel_equity(fig, ax, ap, b):
    tac, cer, fija = b.results["tactica"], b.results["pasiva_cer"], b.results["pasiva_fija"]
    series = [("Táctica bruta", tac.returns[0], INK2, 1.1, "regular"), ("Táctica neta 5 pb", tac.returns[5], INK, 2.6, "bold"),
              ("CER pasivo", cer.returns[5], CYAN, 1.9, "semibold"), ("Tasa fija pasiva", fija.returns[5], CORAL, 1.9, "semibold")]
    ax.set_yscale("log")
    ends = []
    for name, r, c, lw, w in series:
        e = 100 * (1 + r).cumprod()
        ax.plot(e.index, e, color=c, lw=lw, solid_capstyle="round", zorder=4 if lw > 2 else 3)
        ends.append(float(e.iloc[-1]))
    d0, d1 = tac.returns.index[0], tac.returns.index[-1]
    ax.set_xlim(d0, d1 + (d1 - d0) * 0.01)
    ax.set_ylim(92, max(ends) * 1.16)
    _style(ax)
    ticks = [t for t in (100, 120, 140, 160, 180, 200, 240, 280, 340, 400) if t < max(ends) * 1.05]
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    _quarters(ax, d0, d1)
    ax.set_xticklabels([])
    fig.canvas.draw()
    px = ax.transData.transform([(mdates.date2num(d1), v) for v in ends])
    adj = spread(px[:, 1].tolist(), 19 * fig.dpi / 100)
    ys = ax.transData.inverted().transform([(0, v) for v in adj])[:, 1]
    xa, xb = d1 + (d1 - d0) * 0.008, d1 + (d1 - d0) * 0.035
    tint = {CYAN: CYAN_T, CORAL: CORAL_T}
    for (name, _, c, _, w), e, y in zip(series, ends, ys):
        ax.plot([xa, xb], [e, y], color=c, lw=0.9, clip_on=False)
        ax.text(d1 + (d1 - d0) * 0.042, y, f"{name}  {es(e, 0)}", color=tint.get(c, c), size=10, weight=w, va="center", clip_on=False)
    ax.text(d0, ax.get_ylim()[1] * 0.985, "Base 100, pesos nominales, escala logarítmica", color=INK3, size=9.3, va="top")
    # --- posición
    p = b.position.shift(1).loc[d0:d1].fillna(0)
    ap.set_xlim(ax.get_xlim())
    ap.set_ylim(-1.15, 1.15)
    ap.fill_between(p.index, 0, p.where(p > 0, 0), step="post", color=CYAN, alpha=0.85, lw=0)
    ap.fill_between(p.index, 0, p.where(p < 0, 0), step="post", color=CORAL, alpha=0.85, lw=0)
    _style(ap, None)
    ap.axhline(0, color=INK3, lw=0.8)
    ap.set_yticks([])
    _quarters(ap, d0, d1)
    ap.text(d1 + (d1 - d0) * 0.042, 0.62, "Más CER", color=CYAN_T, size=9.5, va="center", weight="semibold")
    ap.text(d1 + (d1 - d0) * 0.042, -0.62, "Más tasa fija", color=CORAL_T, size=9.5, va="center", weight="semibold")


def panel_table(ax, s: dict):
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    m = s["backtest"]["metrics"]
    rows = [("Táctica bruta", m["tactica"]["bruto"], INK2, "regular"), ("Táctica neta 5 pb", m["tactica"]["neto_5pb"], INK, "bold"),
            ("Táctica neta 10 pb", m["tactica"]["neto_10pb"], INK2, "regular"),
            ("CER pasivo", m["pasiva_cer"]["neto_5pb"], CYAN_T, "semibold"), ("Tasa fija pasiva", m["pasiva_fija"]["neto_5pb"], CORAL_T, "semibold")]
    cols = [(0.60, "Retorno"), (0.79, "Sharpe"), (1.0, "Caída máx.")]
    y = 0.985
    for x, t in cols:
        ax.text(x, y, t, ha="right", va="top", size=9.3, color=INK3)
    y -= 0.075
    for name, d, c, w in rows:
        ax.plot([0, 1], [y + 0.016, y + 0.016], color=GRID, lw=0.9)
        ax.text(0, y - 0.022, name, size=10.2, color=c, weight=w, va="center")
        for x, t in zip((0.60, 0.79, 1.0), (f"{es(100 * d['total_return'], 1)}%", es(d["sharpe"]), f"{es(100 * d['max_drawdown'], 1)}%")):
            ax.text(x, y - 0.022, t, ha="right", va="center", size=10.2, color=INK if w == "bold" else INK2, weight=w if w == "bold" else "regular")
        y -= 0.076
    a = m["tactica"]["neto_5pb"]
    lag = s["backtest"]["lag_sensitivity"]
    lk = (s.get("robustness") or {}).get("prueba_de_fuga")
    blocks = [("Aciertos y carry", f"Le gana a 50/50 en {es(100 * a['hit_rate_weekly'], 0)}% de {a['active_weeks']} semanas. "
               f"Carry de {es(100 * m['tactica']['carry_acumulado'], 0)}%."),
              ("Rezago de ejecución", "Alfa neto 5 pb: " + ", ".join(f"T+{k} {es(v['alpha_total_pp_neto_5pb'], 1, True)}" for k, v in lag.items()) + " pp.")]
    if lk:
        blocks.append(("Prueba de fuga", f"Fechar IPC y REM por su mes de referencia inflaría el alfa de "
                       f"{es(lk['correcto']['alpha_total_pp'], 1, True)} a {es(lk['mes_de_referencia']['alpha_total_pp'], 1, True)} pp (hasta {mes(lk['hasta'][:7])}). Acá rige el día de publicación."))
    y -= 0.035
    r, w = ax.figure.canvas.get_renderer(), ax.get_position().width
    low = lambda t: ax.transAxes.inverted().transform((0, t.get_window_extent(r).y0))[1]  # noqa: E731
    for t, body in blocks:
        y = low(ax.text(0, y, t, size=9.8, weight="bold", color=INK, va="top")) - 0.018
        y = low(ax.text(0, y, wrap(ax.figure, body, w, 9.6), size=9.6, color=INK2, va="top", linespacing=1.35)) - 0.042


def kpis(fig, s: dict, y: float, L: float, R: float):
    m, p = s["market"], s["probability_ipc_above_breakeven"]
    a, b = p["rem_insesgado"], p["con_sesgo_historico"]
    rng = lambda k: f"{es(100 * a[k], 0)}–{es(100 * b[k], 0)}%" if round(100 * a[k]) != round(100 * b[k]) else f"{es(100 * a[k], 0)}%"  # noqa: E731
    tint = CORAL_T if m["verdict"] == "tasa_fija_barata" else CYAN_T if m["verdict"] == "cer_barato" else INK
    items = [(f"{es(m['breakeven_6m_monthly_pct'])}%", "Breakeven mensual,\npromedio de 6 IPC", INK), (f"{es(m['rem_6m_monthly_pct'])}%", "REM mensual,\nmismos meses", REMC),
             (es(m["z"], 2, True), "Desvío contra el REM,\nen desvíos estándar", tint), (rng("3m"), "Probabilidad de que el IPC\nsupere al breakeven, 3 meses", INK),
             (rng("6m"), "Misma probabilidad,\na 6 meses", INK)]
    xs = L + (R - L) * np.array([0, 0.185, 0.35, 0.55, 0.80])
    for x, (v, t, c) in zip(xs, items):
        fig.text(x, y, v, size=25, weight="bold", color=c, va="top")
        fig.text(x, y - 0.42 / HEIGHT, t, size=9.8, color=INK3, va="top", linespacing=1.3)


def footer(fig, s: dict, y: float, L: float, R: float):
    st, m, pr = s["backtest"]["stress"], s["market"], s["probability_ipc_above_breakeven"]
    cal = pr["calibration_oos"]["rem_insesgado"]
    risks = [("Cambio de régimen", f"Menos de dos años y un solo ciclo. La peor semana de tasa fija fue {es(100 * st['pasiva_fija']['peor_semana'], 1)}% "
              f"({fecha(st['pasiva_fija']['fecha'])}): un giro fiscal o monetario vuelve vieja la volatilidad que normaliza el desvío."),
             ("Intervención en primario", "Una licitación o un canje que comprime una sola curva mueve el breakeven sin que cambie la inflación esperada. "
              "La señal lo lee como oportunidad."),
             ("Reinversión corta", "Con duración de 0,4 años las canastas renuevan todo el año. La tasa de renovación pesa tanto como acertar la señal."),
             ("Rezago del CER", "El CER paga la inflación de unos 45 a 60 días atrás. Si acelera de golpe, cubre tarde; si se desinfla, sigue cobrando la vieja.")]
    fig.add_artist(plt.Line2D([L, R], [y + 0.15 / HEIGHT] * 2, color=GRID, lw=1.2))
    r, H = fig.canvas.get_renderer(), fig.canvas.get_width_height()[1]
    low = lambda t: t.get_window_extent(r).y0 / H  # noqa: E731
    w, bottom = (R - L) / 4, y
    for i, (t, body) in enumerate(risks):
        x = L + i * w
        fig.text(x, y, t, size=10, weight="bold", color=INK, va="top")
        bottom = min(bottom, low(fig.text(x, y - 0.22 / HEIGHT, wrap(fig, body, w - 0.022, 9), size=9, color=INK2, va="top", linespacing=1.38)))
    bt = s["backtest"]
    note = (
        f"Método. LECAP y BONCAP: pago final con la TEM oficial en base 30/360. CER: coeficiente diario del BCRA con fijado 10 días hábiles antes del pago. "
        f"Curvas Nelson-Siegel robustas; el tramo real se ajusta sólo sobre inflación aún no publicada, y el breakeven mensual surge de Fisher compuesto. "
        f"Error típico de ajuste: {es(m['fit_rmse_bp']['nominal_median'], 0)} pb en tasa fija y {es(m['fit_rmse_bp']['real_median'], 0)} pb en CER, sobre precio. "
        f"Abanico: bootstrap de {pr['n_error_vectors']} encuestas REM; el rango de probabilidades va del REM insesgado al REM con su sesgo histórico. "
        f"Fuera de muestra, la banda 80% cubrió {es(100 * cal['3m']['coverage_80'], 0)}% de los casos a 3 meses ({cal['3m']['n']} observaciones solapadas). "
        f"El breakeven incluye prima de riesgo y de liquidez. Backtest del {fecha(bt['start'])} al {fecha(bt['end'])}, ejecución T+1, costos por punta, "
        f"Sharpe sobre pases a 1 día; las tenencias pasivas son canastas de duración constante netas de 5 pb. Parámetros fijados a priori.")
    src = ("Fuentes: BYMA Open Data (último operado 24hs), BCRA (CER, IPC, pases, REM), INDEC (calendario de difusión), Secretaría de Finanzas (condiciones de emisión). "
           "Material informativo; no es una recomendación de inversión.")
    if s["synthetic"]:
        src = "DATOS SINTÉTICOS: mercado artificial generado para pruebas. Ningún precio es real."
    y = low(fig.text(L, bottom - 0.20 / HEIGHT, wrap(fig, note, R - L, 8.6), size=8.6, color=INK3, va="top", linespacing=1.4))
    fig.text(L, y - 0.08 / HEIGHT, wrap(fig, src, R - L, 8.6), size=8.6, color=INK3, va="top", linespacing=1.4)


def current_quadrant(hist: pd.DataFrame) -> tuple[str, str]:
    md = lambda c: hist[c].shift(1).rolling(250, min_periods=40).median().iloc[-1]  # noqa: E731
    return ("alta" if hist["be_avg"].iloc[-1] > md("be_avg") else "baja",
            "empinada" if hist["slope"].rolling(3, min_periods=1).median().iloc[-1] > md("slope") else "aplanada")


def render(s: dict, nodes: pd.DataFrame, hist: pd.DataFrame, events: pd.DataFrame, b, out: Path) -> dict:
    fam = _fonts()
    plt.rcParams.update({"font.family": [fam, "DejaVu Sans"], "svg.fonttype": "path", "svg.hashsalt": "breakevens", "axes.unicode_minus": True})
    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor=BG, dpi=100)
    L, R = 0.055, 0.955
    n = round((GRID_BOTTOM - GRID_TOP) * 20)                      # filas de 0,05 pulgadas
    gs = GridSpec(n, 100, figure=fig, left=L, right=R, top=Y(GRID_TOP), bottom=Y(GRID_BOTTOM), hspace=0, wspace=0)
    cell = lambda a, b, c0, c1: fig.add_subplot(gs[round((a - GRID_TOP) * 20): round((b - GRID_TOP) * 20), c0:c1])  # noqa: E731
    ax1, ag = cell(4.25, 7.10, 0, 82), cell(7.20, 8.70, 0, 82)
    ax2, ax3 = cell(10.35, 12.75, 0, 59), cell(10.35, 12.75, 69, 100)
    ax4, ap = cell(14.10, 16.35, 0, 47), cell(16.45, 16.95, 0, 47)
    ax5 = cell(13.55, 16.95, 69, 100)

    h, d = headline(s)
    fig.text(L, Y(0.36), "INFLACIÓN IMPLÍCITA ARGENTINA  ·  TASA FIJA CONTRA CER", size=10.5, weight="bold", color=INK3, va="top")
    fig.text(R, Y(0.36), f"Cierre del {fecha(s['as_of'])}  ·  REM publicado el {fecha(s['market']['rem_release'])}", size=10.5, color=INK3, va="top", ha="right")
    t = fig.text(L, Y(0.66), wrap(fig, h, R - L, 27, "bold"), size=27, weight="bold", color=INK, va="top", linespacing=1.14)
    y = t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.canvas.get_width_height()[1]
    t = fig.text(L, y - 0.13 / HEIGHT, wrap(fig, d, (R - L) * 0.97, 13), size=13, color=INK2, va="top", linespacing=1.4)
    y = t.get_window_extent(fig.canvas.get_renderer()).y0 / fig.canvas.get_width_height()[1]
    kpis(fig, s, (y + Y(3.55)) / 2 + 0.36 / HEIGHT, L, R)

    show = nodes.iloc[:8]
    _title(fig, ax1, 3.55, "Qué inflación paga el mercado, mes a mes", sub_main(show), R - L)
    panel_main(fig, ax1, ag, show)
    w = s["who_led"]
    led = (f"En {round(w['hit_rate'] * w['material'])} de {w['material']} revisiones del REM (≥0,05 pp) el mercado ya apuntaba hacia ese lado"
           if w.get("hit_rate") is not None else "Desvío agregado a seis meses sobre su volatilidad histórica")
    _title(fig, ax2, 9.50, "Régimen de sorpresas: desvío del mercado contra el REM", led, 0.58)
    panel_z(fig, ax2, hist, events)
    q = b.quadrants
    sig = q[(q["t_hac"].abs() >= 1.96)]
    qs = ("Ventaja semanal del CER sobre tasa fija. " + ("Ningún cuadrante es significativo" if sig.empty else
          "Sólo es significativa con " + " y ".join(f"inflación {r.level} y curva {r.slope}" for r in sig.itertuples())))
    _title(fig, ax3, 9.50, "Dónde pagó el trade", qs, ax3.get_position().width)
    panel_quad(fig, ax3, q, current_quadrant(hist))
    _title(fig, ax4, 13.40, "Rotar entre CER y tasa fija con igual duración", sub_trade(s), 0.60)
    panel_equity(fig, ax4, ap, b)
    panel_table(ax5, s)
    footer(fig, s, Y(17.75), L, R)
    if s["synthetic"]:
        fig.text(0.5, 0.5, "DATOS SINTÉTICOS", size=84, weight="bold", color=CORAL, alpha=0.20, rotation=32, ha="center", va="center", zorder=50)

    res = audit(fig)
    if s["synthetic"]:
        res["issues"] = [i for i in res["issues"] if "DATOS SINT" not in i]
    fig.savefig(out / "sheet.png", dpi=300, facecolor=BG)
    fig.savefig(out / "sheet.svg", facecolor=BG, metadata={"Date": None})
    plt.close(fig)
    return res
