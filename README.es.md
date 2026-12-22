# Momentum en el S&P 500: ¿sobrevive a los costes, los sesgos y la suerte?

[English version](README.md)

Backtest de una estrategia mensual de momentum sobre la composición **histórica** del S&P 500 (de 2015 a enero de 2026), con fricciones reales de mercado, 30 millones de carteras aleatorias como grupo de control y un intento deliberado de romper el resultado.

![Evolución de un dólar](reports/figures/equity_curve.png)

## La respuesta corta

| Después de costes, feb. 2015 a ene. 2026 | Momentum | SPY |
|---|---:|---:|
| Rentabilidad anual (CAGR) | 12,4 % | **13,9 %** |
| Volatilidad | 23,8 % | **17,8 %** |
| Ratio de Sharpe | 0,53 | **0,71** |
| Caída máxima | -40,3 % | **-33,7 %** |
| Alfa frente a SPY (estadístico t) | -0,7 % (-0,2) | |

**La señal tiene cierto valor, pero la ejecución lo consume.** Antes de costes la estrategia gana un 15,6 % anual, frente al 11,2 % del universo equiponderado del que elige. Las comisiones, 134.828 $ sobre un capital de 250.000 $, restan 3,2 puntos al año y la dejan por detrás de SPY.

![Desglose de la rentabilidad](reports/figures/return_ladder.png)

## Tres hallazgos

### 1. El universo equivocado convierte un 12 % en un 30 %

Aplicar la misma regla a los miembros *actuales* del índice, que es el atajo habitual, multiplica por cinco el patrimonio final. Esas empresas están hoy en el índice porque subieron, y una regla de momentum las compra por el camino.

![Sesgo de supervivencia](reports/figures/survivorship_bias.png)

### 2. Supera al azar, aunque menos cuando se tiene en cuenta el riesgo

El grupo de control son 30 millones de carteras aleatorias del mismo universo, en las mismas fechas y con los mismos costes.

| La estrategia frente a carteras aleatorias | Percentil |
|---|---:|
| Patrimonio final, mismos costes para ambas | 99,2 |
| Patrimonio final, sin costes para ninguna | 98,7 |
| Ratio de Sharpe, sin costes | 91,3 |

La selección de acciones aporta valor, y parte de ese valor es compensación por asumir más riesgo.

![Carteras aleatorias](reports/figures/random_portfolios.png)

### 3. Los parámetros no eran la causa

Entre 72 combinaciones de horizonte, retardo y tamaño de cartera, la regla de partida ocupa el percentil 62: no se eligió mirando el resultado. Solo tres variantes superan el Sharpe de SPY, y la mejor no se distingue estadísticamente de la suerte.

![Rejilla de parámetros](reports/figures/parameter_grid.png)

## Cómo funciona la estrategia

El último día de cotización de cada mes:

1. **Universo.** Acciones que han pertenecido al índice todos los días de los 13 meses anteriores.
2. **Señal.** Rentabilidad logarítmica a 12 y a 6 meses, sin contar el último mes. Cada una se convierte en *z-score* dentro del universo de ese mes y se promedian.
3. **Cartera.** Las 20 mejores, con un 5 % cada una.
4. **Ejecución.** Ventas en la apertura y compras en el cierre. Solo acciones enteras y comisión del 0,23 % con un mínimo de 23 $ por orden.
5. **Eventos.** Si una posición sale del índice o deja de cotizar, se vende ese día y el efectivo espera al siguiente rebalanceo.

## Notebooks

Las explicaciones están en español. Los títulos, los gráficos y el resumen inicial de cada notebook están en inglés.

| Notebook | Pregunta |
|---|---|
| [1 · Datos y universo](notebooks/01_data_and_universe.ipynb) | ¿Son íntegros los precios e incluyen a las empresas que desaparecieron? |
| [2 · Señal de momentum](notebooks/02_momentum_signal.ipynb) | ¿Cómo se construye la puntuación? ¿Mira al futuro? |
| [3 · Ejecución y costes](notebooks/03_execution_and_costs.ipynb) | ¿Qué se pierde entre la señal y la cartera? |
| [4 · Rendimiento](notebooks/04_performance.ipynb) | ¿Bate al mercado? ¿Con qué seguridad? |
| [5 · Carteras aleatorias](notebooks/05_random_portfolios.ipynb) | ¿Es habilidad o azar? |
| [6 · Robustez](notebooks/06_robustness.ipynb) | ¿Qué rompe el resultado? |

## Ingeniería

- **Contabilidad auditada.** La cuenta diaria se reconstruye solo con el registro de órdenes y coincide con el motor en los 2.767 días. Simular 11 años lleva alrededor de 0,1 segundos.
- **La ausencia de *look-ahead* se prueba.** Un test borra todos los precios posteriores al mes *t-1* y comprueba que la clasificación de *t* no cambia.
- **Monte Carlo exacto.** Las carteras se reparten a partir de universos barajados, sin descartar ningún sorteo, y los costes se aplican después de forma analítica. Simular 30 millones de agentes durante 132 meses lleva unos 5 minutos en 4 núcleos y coincide con la media y la varianza teóricas.
- **30 tests** sobre un mercado sintético, que funcionan sin los datos de mercado.

```
src/momentum_backtest/   datos, universo, señal, motor, métricas, Monte Carlo, gráficos
notebooks/               seis notebooks ejecutados
reports/                 figuras y tablas de resultados (CSV)
tests/                   contabilidad, precios de ejecución, look-ahead, estadística
scripts/                 descarga de referencias, ejecución de notebooks
```

## Reproducir

```bash
pip install -e ".[dev]"
pytest                              # no necesita datos de mercado
python scripts/fetch_reference.py   # SPY y letras del Tesoro
bash scripts/run_notebooks.sh       # necesita data/sp500_history.parquet
```

El histórico de precios no se redistribuye. [data/README.md](data/README.md) describe las columnas necesarias.

## Limitaciones

- Un solo mercado y 11 años. Con un *tracking error* del 15 %, distinguir de cero una ventaja de 2 puntos exigiría unos dos siglos de datos.
- Ejecución a los precios oficiales de apertura y cierre, sin impacto de mercado. Cinco puntos básicos de deslizamiento por orden restan otro medio punto anual.
- El número de acciones se calcula con precios ajustados, así que no coincide con el que se habría negociado entonces; los importes y las comisiones apenas cambian.
- Sin límites por sector: energía promedió un 55 % de la cartera en 2022.

## Referencias

Las mismas que en la [versión en inglés](README.md#references).

## Autor

**Daniel Gallego Sánchez** · [GitHub](https://github.com/DaniPro22). Proyecto educativo; no constituye una recomendación de inversión.

El trabajo original se entregó para el Instituto BME, dentro del máster en inteligencia artificial y computación cuántica aplicadas a los mercados financieros.
