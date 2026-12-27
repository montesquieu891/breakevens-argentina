# Tablero de breakevens y sorpresas macro, Argentina

Extrae mes a mes la inflación que descuentan LECAP/BONCAP contra los bonos CER, la compara con la mediana del REM y evalúa el trade de cobertura CER contra tasa fija. La salida es una lámina (`outputs/sheet.png`, `outputs/sheet.svg`) y sus datos.

```bash
uv sync
uv run python -m src.pipeline              # caché versionado, reproducible sin red
uv run python -m src.pipeline --refresh    # actualiza los feeds y recalcula
uv run pytest
```

Otras opciones: `--fast` omite las pruebas de robustez, `--max-stale N` falla si el último precio tiene más de N días hábiles, `--synthetic` arma un mercado artificial con marca de agua en `outputs/synthetic/`.

## Módulos

| Archivo | Qué hace |
|---|---|
| `src/conventions.py` | Calendario hábil, 30/360, fijado del CER y **cuándo se conoce cada dato** |
| `src/data_loader.py` | Feeds, caché acumulativo, modo sintético explícito |
| `src/curves_breakeven.py` | TIR, duración, Nelson-Siegel o spline penalizado, breakevens por Fisher |
| `src/macro_surprises.py` | REM en los mismos nodos, z-score, abanico por bootstrap, calibración |
| `src/backtest.py` | Canastas de igual duración, señal, costos, sensibilidades, prueba de fuga |
| `src/render_sheet.py` | Lámina y auditoría de solapes, recortes y contraste |
| `src/pipeline.py` | Orquestador y escritura de salidas |

## Datos

Todo es real y público. Ninguna fuente pide clave.

| Insumo | Fuente |
|---|---|
| Precios de cierre, plazo 24hs | BYMA Open Data |
| CER diario, IPC mensual, pases a 1 día | API del BCRA v4.0, variables 30, 27 y 150 |
| REM: mediana y percentiles | Base histórica del BCRA (xlsx) |
| TEM, emisión y vencimiento | Planillas de colocaciones de la Secretaría de Finanzas |
| Fechas de publicación | Calendarios de difusión del INDEC y portada de cada informe REM |

**No borres `data/cache/`.** BYMA sólo sirve los últimos dos años. El caché se fusiona en cada corrida y es la única copia de lo que sale de esa ventana.

Si un feed falla se usa el caché, y queda asentado en `data/cache/MANIFEST.json` y en `summary.json`. Si falta el caché el programa corta con código 2: nunca pasa solo a datos sintéticos.

### Mantenimiento manual (`data/reference/`)

* `instruments.csv`: hay que sumar cada LECAP, BONCAP, LECER o BONCER nuevo con su TEM y fechas. El pipeline avisa qué emisiones cotizan y faltan (`unmapped_tickers`).
* `release_calendar.csv`: el IPC está cargado hasta mayo de 2027. Las fechas del REM se agregan al publicarse cada informe. Sin fecha cargada rige una cota tardía: día 16 para el IPC y día 10 para el REM.
* `holidays.csv`: feriados de mercado, cargados hasta diciembre de 2027.

## Decisiones de método

**Rezago del CER.** Un pago en T usa el CER de T menos 10 días hábiles, y el CER del 16 de un mes al 15 del siguiente devenga el IPC del mes anterior. Lo ya publicado no es expectativa: la curva real se ajusta sólo sobre el tramo que todavía depende de IPC sin publicar.

**Reloj CER.** Entre fechas de pago consecutivas hay de 26 a 34 días, pero siempre se devenga un mes de inflación. Medir en días corridos agrega un serrucho artificial de unos 0,2 pp, así que la curva se mide en meses de CER.

**Fechas de información.** El IPC sale a las 16 y el REM cerca de las 18. Ambos se usan recién al cierre de la rueda siguiente. `tests/test_no_lookahead.py` borra el futuro, recalcula y exige el mismo resultado. `summary.json → robustness.prueba_de_fuga` mide cuánto alfa ficticio aparece si se usa el mes de referencia.

**z-score.** Diferencial breakeven menos REM a seis meses, dividido por su desvío estándar en las 250 ruedas previas (mínimo 40). No se le resta la media, para que el signo coincida con "barato" y "caro". La versión centrada está en `z_centered`.

**Probabilidades.** Se informan dos: con el REM como pronóstico insesgado y con su sesgo histórico. Entre 2016 y 2026 el REM tendió a quedarse corto.

**Duración neutral.** Ambas canastas tienen la misma duración modificada (0,40 años), real en CER y nominal en tasa fija. Las tenencias "pasivas" también son canastas de duración constante, porque los papeles vencen.

**Bonos CER con cupón (TX25, TX26, TX28).** BYMA reescala su historia de precios en cada pago, y eso no es comparable con los flujos originales. Quedan fuera de curvas y canastas.

## Límites

* La muestra tiene menos de dos años y un solo ciclo. El alfa de la táctica no es estadísticamente distinto de cero.
* El precio es el último operado, no una punta. En papeles poco líquidos puede ser viejo dentro del día.
* El breakeven incluye prima de riesgo inflacionario y de liquidez. No es inflación esperada pura.
* TAMAR, duales, dólar linked y TY30P quedan afuera.

## Publicación diaria

`.github/workflows/daily_breakevens.yml` corre de lunes a viernes a las 19:17 de Buenos Aires, versiona caché y salidas en la rama principal y deja `outputs/` como adjunto de la corrida.

Para publicar además en GitHub Pages:

1. En Settings → Pages, elegir "GitHub Actions" como origen. En cuentas gratuitas Pages exige que el repositorio sea público.
2. En Settings → Secrets and variables → Actions → Variables, crear `PUBLISH_PAGES` con valor `true`.

El sitio de Pages es visible para cualquiera aunque el repositorio sea privado, salvo en GitHub Enterprise Cloud con acceso restringido.
