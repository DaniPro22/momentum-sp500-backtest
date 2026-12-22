# Momentum on the S&P 500: does it survive costs, bias and luck?

[Versión en español](README.es.md)

An event-driven backtest of a monthly momentum strategy on the **point-in-time** S&P 500 (2015 to January 2026), with real trading frictions, 30 million random portfolios as a control group and a deliberate attempt to break the result.

![Growth of one dollar](reports/figures/equity_curve.png)

## The short answer

| After costs, Feb 2015 to Jan 2026 | Momentum | SPY |
|---|---:|---:|
| Annual return (CAGR) | 12.4% | **13.9%** |
| Volatility | 23.8% | **17.8%** |
| Sharpe ratio | 0.53 | **0.71** |
| Maximum drawdown | -40.3% | **-33.7%** |
| Alpha vs SPY (t-statistic) | -0.7% (-0.2) | |

**The signal has some value; the implementation gives it away.** Before costs the strategy earns 15.6% a year, against 11.2% for the equal-weighted universe it picks from. Commissions of $134,828 on $250,000 of capital take 3.2 points a year and leave it behind SPY.

![Annualised return ladder](reports/figures/return_ladder.png)

## Three findings worth your time

### 1. The wrong universe turns 12% into 30%

Running the same rule on *today's* index members, the usual shortcut, multiplies final wealth by five. Those companies are in the index today because they went up, and a momentum rule buys them on the way.

![Survivorship bias](reports/figures/survivorship_bias.png)

### 2. It beats chance, but less so once risk is counted

The control group is 30 million random portfolios drawn from the same universe, on the same dates and paying the same costs.

| Strategy against random portfolios | Percentile |
|---|---:|
| Final wealth, same costs on both sides | 99.2 |
| Final wealth, no costs on either side | 98.7 |
| Sharpe ratio, no costs | 91.3 |

Stock selection adds value, and part of that value is payment for extra risk.

![Random portfolios](reports/figures/random_portfolios.png)

### 3. The parameters were not the reason

Across 72 combinations of horizon, lag and portfolio size, the base rule ranks in the 62nd percentile, so it was not cherry-picked. Only three variants beat SPY's Sharpe ratio, and the best one is not statistically distinguishable from luck.

![Parameter grid](reports/figures/parameter_grid.png)

## How the strategy works

On the last trading day of each month:

1. **Universe.** Stocks that belonged to the index on every day of the previous 13 months.
2. **Signal.** 12-month and 6-month log returns, both skipping the latest month. Each is converted to a z-score within that month's universe and the two are averaged.
3. **Portfolio.** The top 20 stocks at 5% each.
4. **Execution.** Sell at the open, buy at the close. Whole shares only, commission of 0.23% with a $23 minimum per order.
5. **Events.** A holding that leaves the index or stops trading is sold that day; the cash waits for the next rebalance.

## Notebooks

Explanations are in Spanish; titles, charts and the summary at the top of each notebook are in English.

| Notebook | Question |
|---|---|
| [1 · Data and universe](notebooks/01_data_and_universe.ipynb) | Are the prices sound, and do they include the companies that disappeared? |
| [2 · Momentum signal](notebooks/02_momentum_signal.ipynb) | How is the score built, and does it look ahead? |
| [3 · Execution and costs](notebooks/03_execution_and_costs.ipynb) | Where does the money go between signal and portfolio? |
| [4 · Performance](notebooks/04_performance.ipynb) | Does it beat the market, and how sure can we be? |
| [5 · Random portfolios](notebooks/05_random_portfolios.ipynb) | Is it skill or chance? |
| [6 · Robustness](notebooks/06_robustness.ipynb) | What breaks the result? |

## Engineering

- **Audited accounting.** The daily account is rebuilt from the order log alone and matches the engine on all 2,767 days. The 11-year simulation takes about 0.1 seconds.
- **Look-ahead is tested, not assumed.** A test erases every price after month *t-1* and checks that the ranking at *t* does not move.
- **Exact Monte Carlo.** Portfolios are dealt from shuffled universes, so no draw is wasted, and costs are applied analytically after a single run. 30 million agents over 132 months take about 5 minutes on 4 cores and match the closed-form mean and variance.
- **30 tests** run on a synthetic market, so they work without the proprietary data.

```
src/momentum_backtest/   data, universe, signals, engine, metrics, montecarlo, plots
notebooks/               six executed notebooks
reports/                 figures and result tables (CSV)
tests/                   accounting, execution prices, look-ahead, statistics
scripts/                 reference data download, notebook runner
```

## Reproduce

```bash
pip install -e ".[dev]"
pytest                              # no market data needed
python scripts/fetch_reference.py   # SPY and T-bill yield
bash scripts/run_notebooks.sh       # needs data/sp500_history.parquet
```

The price history is not redistributed. [data/README.md](data/README.md) describes the expected columns.

## Limitations

- One market and 11 years. With a 15% tracking error, separating a 2-point edge from zero would take about two centuries of data.
- Fills at the official open and close, without market impact. Five basis points of slippage per order cost another half point a year.
- Share counts come from back-adjusted prices, so they differ from the ones that would have been traded at the time; amounts and commissions barely change.
- No sector limits: energy averaged 55% of the portfolio in 2022.

## References

- Jegadeesh, N. and Titman, S. (1993). Returns to Buying Winners and Selling Losers. *Journal of Finance*, 48(1).
- Daniel, K. and Moskowitz, T. (2016). [Momentum Crashes](https://www.nber.org/papers/w20439). *Journal of Financial Economics*, 122(2).
- Bailey, D. and López de Prado, M. (2014). [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551). *Journal of Portfolio Management*, 40(5).
- Politis, D. and Romano, J. (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*, 89(428).
- MSCI. [MSCI Momentum Indexes Methodology](https://www.msci.com/indexes/documents/methodology/2_MSCI_Momentum_Indexes_Methodology_20250725.pdf).

## Author

**Daniel Gallego Sánchez** · [GitHub](https://github.com/DaniPro22). Educational project, not investment advice.

The original work was submitted to Instituto BME as part of the master's degree in AI and quantum computing applied to financial markets.
