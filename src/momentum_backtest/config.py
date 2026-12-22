"""Immutable parameter sets. Every experiment in the repo is a variation of these."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SignalConfig:
    """How the momentum score is built.

    ``horizons`` are the formation windows in months. Each one is measured from
    ``skip + horizon`` to ``skip`` months before the rebalance, so the default
    (12, 6) with skip 1 gives ln(P[t-1]/P[t-13]) and ln(P[t-1]/P[t-7]).
    """

    horizons: tuple[int, ...] = (12, 6)
    skip: int = 1
    top_n: int = 20
    membership_months: int = 13
    risk_adjusted: bool = False


@dataclass(frozen=True)
class BacktestConfig:
    """Execution and cost assumptions.

    ``sizing``
        ``"sequential"`` targets exactly 1/N of equity per name and fills orders in
        rank order until cash runs out, so the lowest-ranked names can be missed.
        ``"fee_aware"`` reserves commissions plus ``cash_buffer`` and scales every
        buy pro rata, so no name is starved because of its rank.
    ``no_trade_band``
        A held name is only resized when its weight drifts more than this fraction
        of the target (0.25 means outside 3.75%-6.25% for a 5% target).
    """

    initial_capital: float = 250_000.0
    fee_rate: float = 0.0023
    fee_min: float = 23.0
    slippage_bps: float = 0.0
    top_n: int = 20
    sizing: str = "sequential"
    cash_buffer: float = 0.01
    no_trade_band: float = 0.0

    def __post_init__(self) -> None:
        if self.sizing not in {"sequential", "fee_aware"}:
            raise ValueError(f"unknown sizing policy: {self.sizing}")
        if self.initial_capital <= 0 or self.fee_rate < 0 or self.fee_min < 0:
            raise ValueError("capital must be positive and fees non-negative")

    def fee(self, notional: float) -> float:
        return max(abs(notional) * self.fee_rate, self.fee_min)
