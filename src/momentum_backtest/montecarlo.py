"""Random portfolios ("monkeys") that share the strategy's universe and calendar.

Each agent holds 20 random eligible stocks every month, equally weighted. Costs are a
fixed monthly percentage, so they only shift log wealth by a constant: one gross
simulation is enough to evaluate any cost assumption exactly.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .data import Panel


def holding_returns(panel: Panel, start: int, stop: int, columns: np.ndarray) -> np.ndarray:
    """Close-to-close return of each stock between two rows.

    A stock that leaves the index or stops trading on the way is sold that day under
    the engine's rule and stays in cash. It is *not* dropped from the universe, which
    would let the random agents avoid every delisting with hindsight.
    """
    exits = panel.must_exit[start + 1 : stop + 1, columns]
    first = np.where(exits.any(axis=0), exits.argmax(axis=0), stop - start - 1) + start + 1
    quote = panel.last_quote_row[first, columns]
    return panel.close[quote, columns] / panel.close[start, columns] - 1


@dataclass(frozen=True)
class MonkeyResult:
    log_growth: np.ndarray
    """Gross log growth of every agent over the whole period."""
    sharpe: np.ndarray
    """Gross monthly Sharpe ratio (rf = 0) of every agent."""

    def wealth(self, capital: float, monthly_cost: np.ndarray | float, months: int) -> np.ndarray:
        costs = np.broadcast_to(np.asarray(monthly_cost, dtype=float), (months,))
        return capital * np.exp(self.log_growth.astype(np.float64) + np.log1p(-costs).sum())


def _simulate_chunk(months: list[np.ndarray], k: int, agents: int, seed) -> tuple:
    """One block of agents through every month.

    A random permutation of the universe cut into consecutive groups of k gives
    n // k portfolios, each of them an exact uniform draw without replacement. The
    groups of one permutation are disjoint, so agents are then shuffled to keep the
    path of each one independent from month to month.

    Permutations come from sorting random 64-bit integers whose lowest bits carry the
    stock number, which is several times faster than drawing and rejecting repeats.
    """
    rng = np.random.Generator(np.random.SFC64(seed))
    log_growth = np.zeros(agents, dtype=np.float32)
    total = np.zeros(agents, dtype=np.float32)
    squares = np.zeros(agents, dtype=np.float32)
    for returns in months:
        n = len(returns)
        groups = n // k
        deals = -(-agents // groups)
        mask = np.uint64((1 << n.bit_length()) - 1)
        keys = rng.integers(0, 2**64 - 1, size=(deals, n), dtype=np.uint64, endpoint=True)
        keys = (keys & ~mask) | np.arange(n, dtype=np.uint64)
        keys.sort(axis=1)
        drawn = returns.astype(np.float32).take((keys & mask).astype(np.intp)[:, : groups * k])
        portfolio = drawn.reshape(-1, k).mean(axis=1)
        portfolio = portfolio[rng.permutation(len(portfolio))[:agents]]
        log_growth += np.log1p(portfolio)
        total += portfolio
        squares += portfolio * portfolio
    n = len(months)
    mean = total / n
    deviation = np.sqrt((squares / n - mean**2) * n / (n - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return log_growth, mean / deviation * np.sqrt(12, dtype=np.float32)


def simulate_monkeys(
    monthly_returns: list[np.ndarray],
    agents: int = 30_000_000,
    k: int = 20,
    seed: int = 42,
    chunk: int = 25_000,
    workers: int | None = None,
) -> MonkeyResult:
    """Simulate ``agents`` random portfolios. The result does not depend on ``workers``."""
    if any(len(r) < k or not np.isfinite(r).all() for r in monthly_returns):
        raise ValueError("every month needs at least k finite returns")
    log_growth = np.empty(agents, dtype=np.float32)
    sharpe = np.empty(agents, dtype=np.float32)
    starts = range(0, agents, chunk)
    seeds = np.random.SeedSequence(seed).spawn(len(starts))

    def work(job):
        start, child = job
        size = min(chunk, agents - start)
        block = _simulate_chunk(monthly_returns, k, size, child)
        log_growth[start : start + size], sharpe[start : start + size] = block

    with ThreadPoolExecutor(workers or os.cpu_count()) as pool:
        list(pool.map(work, zip(starts, seeds, strict=True)))
    return MonkeyResult(log_growth, sharpe)


def exact_gross_moments(monthly_returns: list[np.ndarray], k: int = 20) -> tuple[float, float]:
    """Closed-form mean and standard deviation of gross wealth per unit invested.

    Months are independent, and the variance of a k-name average drawn without
    replacement carries the finite-population correction (1 - k/n).
    """
    mean = second = 1.0
    for returns in monthly_returns:
        n = len(returns)
        gross = 1 + returns.mean()
        variance = returns.var(ddof=1) / k * (1 - k / n)
        mean *= gross
        second *= gross**2 + variance
    return float(mean), float(np.sqrt(second - mean**2))
