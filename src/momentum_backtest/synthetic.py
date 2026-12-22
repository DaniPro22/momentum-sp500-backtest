"""Artificial market used by the tests. Its numbers mean nothing financially."""

from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_long(n_symbols: int = 60, start="2012-01-02", end="2016-12-30", seed: int = 0):
    """Long OHLCV frame with a market factor, index changes, delistings and a dual class."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    shape = (len(dates), n_symbols)
    drift = rng.normal(0.0004, 0.0004, n_symbols)
    market = rng.normal(0, 0.008, len(dates))[:, None]
    close = 50 * np.exp(np.cumsum(drift + market + rng.normal(0, 0.012, shape), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.004, shape))
    member = np.ones(shape, dtype=int)
    alive = np.ones(shape, dtype=bool)
    for column in range(0, 6):  # removed from the index but still trading
        member[rng.integers(600, len(dates) - 60) :, column] = 0
    for column in range(6, 12):  # delisted
        alive[rng.integers(600, len(dates) - 60) :, column] = False
    for column in range(12, 16):  # added late
        member[: rng.integers(300, 700), column] = 0

    symbols = np.array([f"S{i:03d}" for i in range(n_symbols)])
    names = np.array([f"Company {i} Inc Common Stock" for i in range(n_symbols)], dtype=object)
    names[20], names[21] = "Twin Inc Class A Common Stock", "Twin Inc Class C Common Stock"
    rows, cols = np.nonzero(alive)
    spread = 1 + np.abs(rng.normal(0, 0.003, len(rows)))
    top = np.maximum(open_, close)[rows, cols]
    bottom = np.minimum(open_, close)[rows, cols]
    return pd.DataFrame(
        {
            "date": dates[rows],
            "symbol": symbols[cols],
            "security_name": names[cols],
            "sector": np.array(["A", "B", "C"])[cols % 3],
            "in_sp500": member[rows, cols],
            "open": open_[rows, cols],
            "high": top * spread,
            "low": bottom / spread,
            "close": close[rows, cols],
            "volume": rng.integers(1e5, 1e6, len(rows)),
        }
    )
