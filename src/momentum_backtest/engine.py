"""Event-driven simulation with whole shares, commissions and forced exits.

Timeline of a rebalance day t:

1. Names that leave the selection are sold at the open.
2. Overweight names are trimmed at the open; size decided with the close of t-1.
3. Underweight and new names are bought at the close; size decided with the open.

On any day, a position that leaves the index is sold at that day's close, and one
that stops trading is sold at its last observed close. Proceeds wait in cash until
the next rebalance.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .data import Panel

EPS = 1e-9


@dataclass(frozen=True)
class BacktestResult:
    daily: pd.DataFrame
    orders: pd.DataFrame
    config: BacktestConfig

    @property
    def equity(self) -> pd.Series:
        """Equity curve that starts at the initial capital, before the first fees.

        The first point sits on the first trade date, whose close is when the
        portfolio is bought. The cost of building it is charged to the next return.
        """
        curve = self.daily["equity"].copy()
        curve.iloc[0] = self.config.initial_capital
        return curve

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().iloc[1:]

    @property
    def fills(self) -> pd.DataFrame:
        return self.orders[self.orders["status"] == "filled"]


class _Book:
    """Cash, share counts and the order log."""

    def __init__(self, panel: Panel, config: BacktestConfig):
        self.panel = panel
        self.config = config
        self.cash = float(config.initial_capital)
        self.shares: dict[int, int] = {}
        self.log: list[tuple] = []

    def record(self, row, column, side, reason, status, price=np.nan, shares=0, fee=0.0):
        self.log.append((row, column, side, reason, status, price, shares, price * shares, fee))

    def sell(self, row: int, column: int, shares: int, price: float, reason: str) -> None:
        price = price * (1 - self.config.slippage_bps / 1e4)
        fee = self.config.fee(shares * price)
        self.cash += shares * price - fee
        left = self.shares[column] - shares
        if left > 0:
            self.shares[column] = left
        else:
            del self.shares[column]
        self.record(row, column, "sell", reason, "filled", price, shares, fee)

    def buy(self, row: int, column: int, shares: int, price: float, reason: str) -> None:
        price = price * (1 + self.config.slippage_bps / 1e4)
        fee = self.config.fee(shares * price)
        if shares * price + fee > self.cash + EPS:
            self.record(row, column, "buy", reason, "rejected_gap_at_close", price)
            return
        self.cash -= shares * price + fee
        self.shares[column] = self.shares.get(column, 0) + shares
        self.record(row, column, "buy", reason, "filled", price, shares, fee)

    def affordable(self, price: float, wanted: int) -> int:
        """Largest whole-share order up to ``wanted`` that cash covers, fee included."""
        shares = min(wanted, int(self.cash // price))
        while shares > 0 and shares * price + self.config.fee(shares * price) > self.cash + EPS:
            shares -= 1
        return shares


def _planned_buys(book: _Book, targets: np.ndarray, prices: np.ndarray) -> dict[int, int]:
    """Shares to add per target name, decided with opening prices only."""
    config = book.config
    held_value = sum(n * prices[c] for c, n in book.shares.items())
    equity = book.cash + held_value
    if config.sizing == "sequential":
        target = equity / config.top_n
    else:
        target = equity * (1 - config.cash_buffer) / config.top_n

    gaps = {}
    for column in targets:
        price = prices[column]
        if not price > 0:
            continue
        gap = target - book.shares.get(column, 0) * price
        band = config.no_trade_band * target if column in book.shares else 0.0
        if gap > max(EPS, band):
            gaps[column] = gap

    if config.sizing == "fee_aware" and gaps:
        fees = sum(config.fee(gap) for gap in gaps.values())
        available = max(book.cash - fees, 0.0) * (1 - config.cash_buffer)
        scale = min(1.0, available / sum(gaps.values()))
        gaps = {column: gap * scale for column, gap in gaps.items()}
    return {column: int(gap // prices[column]) for column, gap in gaps.items()}


def _rebalance(book: _Book, row: int, targets: np.ndarray, last: np.ndarray) -> None:
    panel, config = book.panel, book.config
    opens, closes = panel.open[row], panel.close[row]
    previous = max(row - 1, 0)
    prior_close = panel.close[np.maximum(last[previous], 0), np.arange(len(panel.symbols))]
    wanted = set(targets.tolist())

    for column in sorted(set(book.shares) - wanted):
        if opens[column] > 0:
            book.sell(row, column, book.shares[column], opens[column], "exit")
        else:
            book.record(row, column, "sell", "exit", "no_open_quote")

    equity = book.cash + sum(n * prior_close[c] for c, n in book.shares.items())
    target = equity / config.top_n
    if config.sizing == "fee_aware":
        target *= 1 - config.cash_buffer
    for column in targets:
        if column not in book.shares:
            continue
        excess = book.shares[column] * prior_close[column] - target
        if excess <= max(EPS, config.no_trade_band * target):
            continue
        shares = int(excess // prior_close[column])
        if shares <= 0:
            continue
        if opens[column] > 0:
            book.sell(row, column, shares, opens[column], "trim")
        else:
            book.record(row, column, "sell", "trim", "no_open_quote")

    decision = np.where(opens > 0, opens, prior_close)
    for column, wanted_shares in _planned_buys(book, targets, decision).items():
        reason = "top_up" if column in book.shares else "entry"
        if not (opens[column] > 0 and closes[column] > 0):
            book.record(row, column, "buy", reason, "no_quote")
            continue
        shares = book.affordable(decision[column], wanted_shares)
        if shares <= 0:
            status = "below_one_share" if wanted_shares <= 0 else "no_cash"
            book.record(row, column, "buy", reason, status, closes[column])
            continue
        book.buy(row, column, shares, closes[column], reason)


def run_backtest(
    panel: Panel,
    rebalance_rows: np.ndarray,
    selections: list[np.ndarray],
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Simulate from the first to the last rebalance row (both included)."""
    config = config or BacktestConfig()
    if len(rebalance_rows) != len(selections):
        raise ValueError("one selection per rebalance date is required")
    if any(len(s) != config.top_n for s in selections):
        raise ValueError(f"every selection must hold exactly {config.top_n} names")

    book = _Book(panel, config)
    schedule = dict(zip((int(r) for r in rebalance_rows), selections, strict=True))
    last = panel.last_quote_row
    must_exit = panel.must_exit
    daily = []
    for row in range(int(rebalance_rows[0]), int(rebalance_rows[-1]) + 1):
        if row in schedule:
            _rebalance(book, row, schedule[row], last)

        for column in [c for c in book.shares if must_exit[row, c]]:
            quoted = np.isfinite(panel.close[row, column])
            reason = "index_removal" if quoted else "stopped_trading"
            price = panel.close[last[row, column], column]
            book.sell(row, column, book.shares[column], price, reason)

        columns = np.fromiter(book.shares.keys(), dtype=int, count=len(book.shares))
        shares = np.fromiter(book.shares.values(), dtype=float, count=len(book.shares))
        invested = float(shares @ panel.close[row, columns])
        daily.append((book.cash, invested, book.cash + invested, len(columns), row in schedule))

    index = panel.dates[int(rebalance_rows[0]) : int(rebalance_rows[-1]) + 1]
    daily_frame = pd.DataFrame(
        daily, columns=["cash", "invested", "equity", "positions", "rebalance"], index=index
    )
    orders = pd.DataFrame(
        book.log,
        columns=["row", "col", "side", "reason", "status", "price", "shares", "notional", "fee"],
    )
    orders.insert(0, "date", panel.dates[orders["row"].to_numpy(int)])
    orders.insert(1, "symbol", panel.symbols[orders["col"].to_numpy(int)])
    return BacktestResult(daily_frame, orders.drop(columns=["row", "col"]), config)
