"""Glue used by the notebooks: run a variation end to end and summarise it."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .config import BacktestConfig, SignalConfig
from .data import Panel, load_panel, load_reference_series
from .engine import BacktestResult, run_backtest
from .montecarlo import holding_returns
from .signals import build_scores, select_top
from .universe import build_eligibility, month_end_rows

ROOT = Path(__file__).resolve().parents[2]
PRICES = ROOT / "data" / "sp500_history.parquet"
REFERENCE = ROOT / "data" / "reference.csv"
TABLES = ROOT / "reports" / "tables"


def load_inputs() -> tuple[Panel, pd.Series, pd.Series]:
    """Price panel, SPY daily total return and daily risk-free rate."""
    reference = load_reference_series(REFERENCE)
    spy = reference["spy_adj_close"].pct_change().rename("SPY")
    return load_panel(PRICES), spy, metrics.daily_risk_free(reference["tbill_yield"], spy.index)


def save_table(table: pd.DataFrame | pd.Series, name: str) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES / f"{name}.csv", float_format="%.6g")


@dataclass(frozen=True)
class Strategy:
    """Signals, selections and calendar of one configuration."""

    panel: Panel
    ends: np.ndarray
    first: int
    eligible: np.ndarray
    scores: np.ndarray
    picks: list[np.ndarray]
    config: SignalConfig

    @property
    def rows(self) -> np.ndarray:
        return self.ends[self.first :]

    @property
    def selections(self) -> list[np.ndarray]:
        return self.picks[self.first :]

    def run(self, config: BacktestConfig | None = None) -> BacktestResult:
        config = replace(config or BacktestConfig(), top_n=self.config.top_n)
        return run_backtest(self.panel, self.rows, self.selections, config)

    def universe_returns(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """(columns, holding returns) of every rankable stock, one entry per month."""
        out = []
        for m in range(self.first, len(self.ends) - 1):
            columns = np.flatnonzero(np.isfinite(self.scores[m]))
            columns = columns[np.isfinite(self.panel.close[self.ends[m], columns])]
            out.append(
                (columns, holding_returns(self.panel, self.ends[m], self.ends[m + 1], columns))
            )
        return out

    def turnover(self) -> pd.Series:
        """Share of names replaced at each rebalance after the first."""
        chosen = self.selections
        values = [
            len(np.setdiff1d(now, before)) / len(now)
            for before, now in zip(chosen[:-1], chosen[1:], strict=True)
        ]
        return pd.Series(values, index=self.panel.dates[self.rows[1:]])


def build_strategy(
    panel: Panel,
    config: SignalConfig | None = None,
    start: str = "2015-01-01",
    eligible: np.ndarray | None = None,
) -> Strategy:
    config = config or SignalConfig()
    ends = month_end_rows(panel.dates)
    if eligible is None:
        eligible = build_eligibility(panel, ends, config.membership_months)
    scores = build_scores(panel, ends, eligible, config)
    first = int(np.flatnonzero(panel.dates[ends] >= pd.Timestamp(start))[0])
    return Strategy(panel, ends, first, eligible, scores, select_top(scores, config.top_n), config)


def selection_returns(strategy: Strategy) -> pd.DataFrame:
    """Frictionless monthly returns: momentum picks vs the equal-weighted universe."""
    rows = []
    for (columns, returns), picks in zip(
        strategy.universe_returns(), strategy.selections[:-1], strict=True
    ):
        rows.append((returns[np.isin(columns, picks)].mean(), returns.mean()))
    index = strategy.panel.dates[strategy.rows[1:]]
    return pd.DataFrame(rows, columns=["momentum", "universe"], index=index)


def fee_drag(result: BacktestResult) -> pd.Series:
    """Commissions per month as a fraction of that month's closing equity."""
    fees = result.fills.groupby("date")["fee"].sum()
    equity = result.daily["equity"]
    by_month = fees.reindex(equity.index, fill_value=0.0).resample("ME").sum()
    return by_month / equity.resample("ME").last()


def describe(result: BacktestResult, benchmark: pd.Series, rf: pd.Series | float) -> pd.Series:
    """Performance summary plus the cost figures of a run."""
    returns = result.returns
    if isinstance(rf, pd.Series):
        rf = rf.reindex(returns.index)
    out = metrics.summary(returns, benchmark.reindex(returns.index), rf)
    out["Final equity"] = result.equity.iloc[-1]
    out["Commissions"] = result.fills["fee"].sum()
    out["Orders"] = len(result.fills)
    return out


def profit_by_stock(result: BacktestResult, panel: Panel) -> pd.Series:
    """Net profit of every stock ever held, commissions included. Sums to the total gain."""
    fills = result.fills
    sign = np.where(fills["side"] == "sell", 1, -1)
    cash_flow = (sign * fills["notional"] - fills["fee"]).groupby(fills["symbol"]).sum()
    held = (-sign * fills["shares"]).groupby(fills["symbol"]).sum()
    row = panel.dates.get_loc(result.daily.index[-1])
    last = pd.Series(panel.close[row], index=panel.symbols).reindex(held.index)
    open_value = (held * last).where(held > 0, 0.0)
    return (cash_flow + open_value).sort_values(ascending=False)
