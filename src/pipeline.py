"""Orquestador: datos → curvas → sorpresa → backtest → CSV/JSON → lámina.

    uv run python -m src.pipeline              # usa el caché versionado
    uv run python -m src.pipeline --refresh    # actualiza feeds y recalcula
    uv run python -m src.pipeline --synthetic  # demo artificial, con marca de agua
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import curves_breakeven as cb
from . import data_loader as dl
from . import macro_surprises as ms

OUT = dl.ROOT / "outputs"

RISKS = {
    "cambio_de_regimen": "Cambio de régimen fiscal, monetario o cambiario: la relación breakeven-REM se estimó en menos de dos "
                         "años y un solo ciclo. La volatilidad que normaliza el z-score puede quedar vieja en días.",
    "intervencion_primaria": "Compresión abrupta por licitaciones, canjes o compras oficiales en una sola curva: mueve el breakeven "
                             "sin que cambie la inflación esperada, y la señal lo lee como oportunidad.",
    "reinversion": "Reinversión en tramos muy cortos: con duración de 0,4 años las canastas rotan todo el año y la tasa de "
                   "renovación pesa tanto como el acierto de la señal.",
    "rezago_cer": "Rezago del CER (10 días hábiles más la publicación del IPC, unos 45-60 días): si la inflación acelera de golpe, "
                  "el bono CER cobra tarde; si se desinfla, sigue cobrando la inflación vieja.",
    "prima_y_liquidez": "El breakeven no es inflación esperada pura: incluye prima por riesgo inflacionario y liquidez relativa.",
}


def _leak_job(_=None) -> dict:
    """Repite TODO el backtest con el error clásico: datos conocidos en su mes de referencia."""
    md = dl.load("cache")
    out = {}
    end = md.ipc.index[-1].to_timestamp("M").normalize()       # con calendario errado falta el CER posterior
    for name, rel in (("correcto", md.releases), ("mes_de_referencia", None)):
        if rel is None:
            ref = pd.read_csv(dl.REF / "release_calendar.csv")
            md.releases = bt.ReferenceMonthCalendar(ref, md.calendar)
        sub = md.prices.index[md.prices.index <= end]
        snaps = {t: s for t in sub if (s := cb.snapshot(md, t)) is not None}
        h = ms.gap_history(md, snaps)
        r = bt.run(md, snaps, h, extras=False)
        m = r.metrics["tactica"]["neto_5pb"]
        out[name] = {k: m[k] for k in ("sharpe", "alpha_sharpe", "alpha_total_pp", "total_return")}
    out["hasta"] = str(end.date())
    out["alpha_fantasma_pp"] = out["mes_de_referencia"]["alpha_total_pp"] - out["correcto"]["alpha_total_pp"]
    return out


def _spline_job(as_of) -> dict:
    """Robustez: el mismo diferencial con spline penalizado en lugar de Nelson-Siegel."""
    md = dl.load("cache")
    snaps = cb.build_history(md, "penalized_spline")
    h = ms.gap_history(md, snaps)
    return dict(gap=h["gap"].tolist(), last_gap=float(h.loc[as_of, "gap"]), last_z=float(h.loc[as_of, "z"]),
                be=float(h.loc[as_of, "be_avg"]), rmse_nominal_bp=float(h["rmse_nominal"].median()),
                rmse_real_bp=float(h["rmse_real"].median()))


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 5)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (pd.Timestamp, pd.Period)):
        return str(x.date()) if isinstance(x, pd.Timestamp) else str(x)
    return x


def verdict(z: float, gap: float) -> str:
    if abs(z) < 0.5:
        return "neutral"
    return "tasa_fija_barata" if gap > 0 else "cer_barato"


def write_index(s: dict, out: Path) -> None:
    """Página estática mínima para GitHub Pages."""
    m = s["market"]
    warn = "<p class=w>DATOS SINTÉTICOS: ningún precio es real.</p>" if s["synthetic"] else ""
    links = "".join(f'<li><a href="{f}">{t}</a></li>' for f, t in (
        ("sheet.svg", "Lámina en SVG"), ("breakevens.csv", "Breakevens por mes"), ("breakevens_history.csv", "Historia del diferencial"),
        ("trades.csv", "Operaciones del backtest"), ("equity.csv", "Curvas de equidad"), ("summary.json", "Resumen técnico")))
    alt = (f"Breakeven a seis meses {m['breakeven_6m_monthly_pct']:.2f}% mensual contra {m['rem_6m_monthly_pct']:.2f}% del REM; "
           f"desvío {m['z']:+.2f}").replace(".", ",")
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Breakevens de inflación, Argentina: {s['as_of']}</title>
<style>:root{{color-scheme:dark}}body{{margin:0;background:#0b1116;color:#b4c0c8;font:15px/1.5 Inter,system-ui,sans-serif}}
main{{max-width:1200px;margin:auto;padding:16px}}img{{width:100%;height:auto;display:block}}ul{{display:flex;flex-wrap:wrap;gap:8px 22px;list-style:none;padding:0}}
a{{color:#54d1c7}}.w{{color:#ff8d7d;font-weight:700}}</style></head>
<body><main>{warn}<a href="sheet.png"><img src="sheet.png" alt="{alt}" width="4200" height="6000"></a><ul>{links}</ul></main></body></html>
""")


def run(mode: str = "cache", out: Path = OUT, robustness: bool = True) -> dict:
    from .render_sheet import render      # import diferido: matplotlib sólo si hace falta

    md = dl.load(mode)
    robustness = robustness and mode != "synthetic"
    out.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(2) if robustness else None
    leak_f = pool.submit(_leak_job) if pool else None

    snaps = cb.build_history(md)
    if not snaps:
        raise dl.DataUnavailable("No hay ninguna rueda con precios suficientes en ambas curvas")
    hist = ms.gap_history(md, snaps)
    t = hist.index[-1]
    snap = snaps[t]
    spline_f = pool.submit(_spline_job, t) if pool else None

    path, survey = ms.rem_path(md, t, snap.first_month)
    fans = {b: ms.fan(md, t, snap.first_month, 12, b) for b in (False, True)}
    prob = {name: {f"{H}m": ms.prob_above(fans[b], snap, H) for H in (3, 6)}
            for name, b in (("rem_insesgado", False), ("con_sesgo_historico", True))}
    calib = {"rem_insesgado": ms.calibration(md, snaps, False), "con_sesgo_historico": ms.calibration(md, snaps, True)}
    events = ms.lead_events(md, snaps, hist)
    lead = ms.lead_regression(events)
    b = bt.run(md, snaps, hist)

    # ---- tabla de nodos
    nodes = snap.nodes.join(path.rename(columns={"median": "rem_median_pct", "p10": "rem_p10", "p25": "rem_p25",
                                                 "p75": "rem_p75", "p90": "rem_p90", "source": "rem_source"}))
    nodes = nodes.join(fans[False].monthly)
    nodes["gap_pp"] = nodes["breakeven_pct"] - nodes["rem_median_pct"]
    nodes["prob_ipc_above"] = ms.prob_above_monthly(fans[False], nodes["breakeven_pct"].to_numpy())
    nodes["label"] = np.where(nodes["gap_pp"].abs() < 0.05, "En línea", np.where(nodes["gap_pp"] < 0, "CER barato", "Tasa fija barata"))
    nodes.insert(0, "as_of", t.date())
    nodes = nodes[~nodes["extrapolated"]]

    rob = {}
    if pool:
        sp = spline_f.result()
        n = min(len(sp["gap"]), len(hist))
        rob = dict(spline=dict({k: v for k, v in sp.items() if k != "gap"},
                               corr_gap_vs_ns=float(np.corrcoef(sp["gap"][-n:], hist["gap"].iloc[-n:])[0, 1])),
                   prueba_de_fuga=leak_f.result())
        pool.shutdown()

    last = hist.iloc[-1]
    age = int(np.busday_count(t.date(), pd.Timestamp.now().date()))
    r5 = {k: (1 + b.results[k].returns[0]).rolling(5).apply(np.prod, raw=True) - 1 for k in ("pasiva_fija", "pasiva_cer")}
    stress = {k: dict(peor_semana=float(v.min()), fecha=v.idxmin()) for k, v in r5.items()}
    summary = dict(
        as_of=t, data_mode=mode, synthetic=mode == "synthetic", sessions_since_as_of=age,
        market=dict(settle=snap.settle, cer_known_through=snap.cer_known, first_unpublished_ipc=snap.first_month,
                    rem_survey=survey, rem_release=md.releases.release_date("REM", survey),
                    breakeven_6m_monthly_pct=last["be_avg"], rem_6m_monthly_pct=last["rem_avg"], gap_pp=last["gap"],
                    gap_vol_pp=last["gap_vol"], z=last["z"], z_centered=last["z_centered"], slope_pp=last["slope"],
                    dslope_10d_pp=last["dslope"], verdict=verdict(last["z"], last["gap"]), position=b.position.iloc[-1],
                    fit_rmse_bp=dict(nominal=snap.nominal.rmse_bp, real=snap.real.rmse_bp,
                                     nominal_median=hist["rmse_nominal"].median(), real_median=hist["rmse_real"].median())),
        probability_ipc_above_breakeven=dict(prob, n_error_vectors=fans[False].n_errors, effective_n=fans[False].eff_n,
                                             calibration_oos=calib),
        who_led=dict(lead, note="Lectura ex post; no alimenta señales. El REM es mensual y el mercado cotiza a diario: "
                                "parte de la ventaja es sólo frecuencia."),
        backtest=dict(start=b.start, end=b.end, sessions=len(b.rf), annualization=bt.ANN, risk_free="Pases a 1 día entre terceros (BCRA var. 150)",
                      signal=dict(z0=bt.Z0, w_level=bt.W_LEVEL, w_slope=bt.W_SLOPE, step=bt.STEP, tuned=False),
                      metrics=b.metrics, lag_sensitivity=b.lag_sensitivity.to_dict("index"),
                      parameter_sensitivity=b.param_sensitivity.to_dict("records"), quadrants=b.quadrants.to_dict("records"),
                      stress=stress, duration=dict(max_abs_mismatch_years=float((b.log.md_cer - b.log.md_fixed).abs().max()),
                                                   target_median=float(b.log.target.median()))),
        robustness=rob, risks=RISKS,
        assumptions=[
            "Precios: último operado del día en BYMA (plazo 24hs), no punta ni precio de cierre ajustado. Costos por punta: 5 y 10 pb.",
            "IPC (16:00) y REM (~18:00) se consideran operables recién en la rueda siguiente a su publicación oficial.",
            "Las tenencias 'pasivas' son canastas de duración constante (0,40 años): los papeles vencen y un buy-and-hold literal no existe.",
            "Duración neutral = igual duración modificada en ambas patas, real en CER y nominal en tasa fija.",
            "Más allá del 7.º mes el REM no publica mediana mensual: se reparte el remanente de la variación a 12 meses.",
            "Duales, TAMAR, dólar linked y bonos con opción (TY30P) quedan fuera de ambas curvas.",
        ],
        provenance=dict(sources={
            "precios": "BYMA Open Data, cierre diario 24hs (ventana móvil de ~2 años; el caché acumula)",
            "cer_ipc_pases": "API BCRA v4.0 (variables 30, 27 y 150)", "rem": "BCRA, base histórica completa (xlsx)",
            "condiciones_de_emision": "Secretaría de Finanzas, planillas de colocaciones 2024-2026 y licitación dic-2026",
            "fechas_ipc": "INDEC, calendarios de difusión en PDF", "fechas_rem": "BCRA, fecha impresa en cada informe",
            "feriados": "BYMA (ruedas sin operaciones) y argentinadatos.com"}, status=md.status),
    )
    summary = _clean(summary)

    # ---- salidas
    nodes.reset_index().to_csv(out / "breakevens.csv", index=False, float_format="%.5f")
    hist.to_csv(out / "breakevens_history.csv", float_format="%.5f")
    b.results["tactica"].trades.to_csv(out / "trades.csv", index=False, float_format="%.6f")
    eq = pd.DataFrame({f"{k}_{c}pb": (1 + v.returns[c]).cumprod() for k, v in b.results.items() for c in bt.COSTS})
    eq.to_csv(out / "equity.csv", float_format="%.6f")
    snap.table.sort_values(["leg", "maturity"]).to_csv(out / "instruments_snapshot.csv", float_format="%.6f")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    layout = render(summary, nodes, hist, events, b, out)
    write_index(summary, out)
    summary["layout_audit"] = layout
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--refresh", action="store_true", help="actualiza el caché desde los feeds")
    g.add_argument("--synthetic", action="store_true", help="mercado artificial, con marca de agua")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--fast", action="store_true", help="omite las pruebas de robustez")
    ap.add_argument("--max-stale", type=int, default=None, help="falla si el último precio tiene más de N días hábiles")
    a = ap.parse_args()
    mode = "live" if a.refresh else "synthetic" if a.synthetic else "cache"
    out = a.out or (OUT / "synthetic" if a.synthetic else OUT)
    try:
        s = run(mode, out, not a.fast)
    except dl.DataUnavailable as e:
        print(f"DATOS NO DISPONIBLES: {e}", file=sys.stderr)
        return 2
    m, k = s["market"], s["backtest"]["metrics"]["tactica"]["neto_5pb"]
    print(f"{s['as_of']} [{mode}] BE6m {m['breakeven_6m_monthly_pct']:.2f}% REM {m['rem_6m_monthly_pct']:.2f}% "
          f"z {m['z']:+.2f} pos {m['position']:+.2f} | Sharpe neto 5pb {k['sharpe']:.2f} alfa {k['alpha_total_pp']:+.2f} pp")
    for name, f in s["provenance"]["status"].get("feeds", {}).items():
        if not f["ok"]:
            print(f"AVISO feed {name}: {f['error']} (se usó el caché)", file=sys.stderr)
    if s["provenance"]["status"].get("unmapped_tickers"):
        print("AVISO emisiones sin cargar en instruments.csv:", s["provenance"]["status"]["unmapped_tickers"], file=sys.stderr)
    if s["layout_audit"]["issues"]:
        print("AVISO lámina:", s["layout_audit"]["issues"], file=sys.stderr)
    if a.max_stale is not None and s["sessions_since_as_of"] > a.max_stale:
        print(f"DATOS VIEJOS: último precio {s['as_of']}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
