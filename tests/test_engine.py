from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from momentum_backtest.config import BacktestConfig
from momentum_backtest.data import Panel
from momentum_backtest.engine import run_backtest
from momentum_backtest.experiments import profit_by_stock


def tiny_panel(open_, close, member=None):
    close = np.asarray(close, dtype=float)
    dates = pd.bdate_range("2020-01-01", periods=len(close))
    symbols = pd.Index([f"S{i}" for i in range(close.shape[1])])
    member = np.ones(close.shape, bool) if member is None else np.asarray(member, bool)
    labels = pd.Series("x", index=symbols)
    return Panel(dates, symbols, np.asarray(open_, float), close, member, close, labels, labels)


def test_hand_computed_round_trip():
    """Buy A at the close of day 0; on day 1 sell it at the open and buy B at the close."""
    panel = tiny_panel(open_=[[10, 20], [12, 20]], close=[[10, 20], [13, 19]])
    config = BacktestConfig(initial_capital=10_000, top_n=1)
    result = run_backtest(panel, np.array([0, 1]), [np.array([0]), np.array([1])], config)
    # 997 shares is the most that 10,000 covers with the 23 dollar commission
    cash = 10_000 - 997 * 10 - 23
    cash += 997 * 12 * (1 - 0.0023)
    # sized with the 20 open, commission included, and paid at the 19 close
    shares = next(n for n in range(700, 0, -1) if n * 20 * 1.0023 <= cash)
    assert result.fills["shares"].tolist() == [997, 997, shares]
    assert result.fills["price"].tolist() == [10, 12, 19]
    assert result.daily["cash"].iloc[-1] == pytest.approx(cash - shares * 19 * 1.0023)


def test_fee_minimum():
    config = BacktestConfig()
    assert config.fee(5_000) == 23
    assert config.fee(20_000) == pytest.approx(46)


@pytest.mark.parametrize("sizing", ["sequential", "fee_aware"])
def test_accounting_identities(strategy, sizing):
    result = strategy.run(BacktestConfig(sizing=sizing))
    daily, fills = result.daily, result.fills
    assert (daily["cash"] >= -1e-6).all()
    assert (fills["shares"] == fills["shares"].round()).all()
    signed = fills["notional"].where(fills["side"] == "sell", -fills["notional"])
    expected = 250_000 + signed.sum() - fills["fee"].sum()
    assert daily["cash"].iloc[-1] == pytest.approx(expected)
    fee = np.maximum(fills["notional"] * 0.0023, 23)
    np.testing.assert_allclose(fills["fee"], fee)


def test_execution_prices(panel, strategy):
    fills = strategy.run().fills
    rows = panel.dates.get_indexer(fills["date"])
    cols = panel.symbols.get_indexer(fills["symbol"])
    at_open = fills["reason"].isin(["exit", "trim"]).to_numpy()
    np.testing.assert_allclose(fills["price"][at_open], panel.open[rows, cols][at_open])
    traded_at_close = ~at_open & (fills["reason"] != "stopped_trading").to_numpy()
    np.testing.assert_allclose(
        fills["price"][traded_at_close], panel.close[rows, cols][traded_at_close]
    )


def test_index_removal_sells_at_that_close():
    member = [[1], [1], [0], [0]]
    panel = tiny_panel(open_=[[10]] * 4, close=[[10], [11], [9], [20]], member=member)
    config = BacktestConfig(initial_capital=10_000, top_n=1)
    result = run_backtest(panel, np.array([0]), [np.array([0])], config)
    assert len(result.daily) == 1
    panel_rows = np.array([0, 3])
    result = run_backtest(panel, panel_rows, [np.array([0])] * 2, config)
    sale = result.fills[result.fills["reason"] == "index_removal"].iloc[0]
    assert (sale["price"], sale["date"]) == (9, panel.dates[2])


def test_stock_that_vanishes_is_sold_at_last_close():
    close = [[10.0], [8.0], [np.nan], [np.nan]]
    panel = tiny_panel(open_=close, close=close)
    config = BacktestConfig(initial_capital=10_000, top_n=1)
    result = run_backtest(panel, np.array([0, 3]), [np.array([0])] * 2, config)
    sale = result.fills[result.fills["reason"] == "stopped_trading"].iloc[0]
    assert (sale["price"], sale["date"]) == (8, panel.dates[2])


def test_fee_aware_sizing_keeps_more_positions(strategy):
    plain = strategy.run(BacktestConfig()).daily
    aware = strategy.run(BacktestConfig(sizing="fee_aware")).daily
    on_dates = plain["rebalance"]
    assert aware["positions"][on_dates].mean() > plain["positions"][on_dates].mean()


def test_no_trade_band_saves_commissions(strategy):
    base = BacktestConfig(sizing="fee_aware")
    banded = strategy.run(replace(base, no_trade_band=0.25)).fills["fee"].sum()
    assert banded < strategy.run(base).fills["fee"].sum()


def test_first_return_carries_the_entry_fees(strategy):
    result = strategy.run()
    assert result.equity.iloc[0] == 250_000
    assert (1 + result.returns).prod() * 250_000 == pytest.approx(result.daily["equity"].iloc[-1])


def test_profit_by_stock_adds_up(panel, strategy):
    result = strategy.run()
    gain = result.daily["equity"].iloc[-1] - 250_000
    assert profit_by_stock(result, panel).sum() == pytest.approx(gain)
