"""Loading and validation of the price panel and of the reference series."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

PRICE_COLUMNS = ["date", "symbol", "security_name", "sector", "in_sp500", "open", "close", "volume"]


@dataclass(frozen=True)
class Panel:
    """Wide (dates x symbols) view of the market. Missing quotes are NaN."""

    dates: pd.DatetimeIndex
    symbols: pd.Index
    open: np.ndarray
    close: np.ndarray
    member: np.ndarray
    dollar_volume: np.ndarray
    names: pd.Series
    sectors: pd.Series

    def __post_init__(self) -> None:
        shape = (len(self.dates), len(self.symbols))
        for field in ("open", "close", "member", "dollar_volume"):
            if getattr(self, field).shape != shape:
                raise ValueError(f"{field} does not match dates x symbols")
        if not self.dates.is_monotonic_increasing or not self.dates.is_unique:
            raise ValueError("dates must be unique and increasing")

    @cached_property
    def last_quote_row(self) -> np.ndarray:
        """For every cell, the latest row up to it with a valid quote (-1 if none)."""
        rows = np.where(np.isfinite(self.close), np.arange(len(self.close))[:, None], -1)
        return np.maximum.accumulate(rows, axis=0)

    @cached_property
    def must_exit(self) -> np.ndarray:
        """True where a holding has to be closed: index removal or missing quote."""
        last = self.last_quote_row
        previous = np.vstack([np.full((1, last.shape[1]), -1), last[:-1]])
        was_member = np.take_along_axis(self.member, np.maximum(previous, 0), axis=0)
        return np.isnan(self.close) | (was_member & (previous >= 0) & ~self.member)

    def truncate(self, last_row: int) -> Panel:
        """The panel as it was known at the close of ``last_row``."""
        stop = last_row + 1
        return replace(
            self,
            dates=self.dates[:stop],
            open=self.open[:stop],
            close=self.close[:stop],
            member=self.member[:stop],
            dollar_volume=self.dollar_volume[:stop],
        )


def validate_long(frame: pd.DataFrame) -> pd.DataFrame:
    """Structural checks. Returns one row per check; raises if any of them fails."""
    prices = frame[["open", "high", "low", "close"]].to_numpy(float)
    high, low = prices[:, 1], prices[:, 2]
    checks = {
        "duplicated (date, symbol)": int(frame.duplicated(["date", "symbol"]).sum()),
        "missing or non-positive price": int((~(prices > 0)).any(axis=1).sum()),
        "negative or missing volume": int((~(frame["volume"].to_numpy(float) >= 0)).sum()),
        "high below or low above the bar": int(
            ((high < prices.max(axis=1)) | (low > prices.min(axis=1))).sum()
        ),
        "membership flag outside {0, 1}": int((~frame["in_sp500"].isin([0, 1])).sum()),
        "weekend dates": int((~np.is_busday(frame["date"].to_numpy("datetime64[D]"))).sum()),
    }
    report = pd.DataFrame({"check": checks.keys(), "bad_rows": checks.values()})
    if report["bad_rows"].any():
        raise ValueError(f"data validation failed:\n{report.to_string(index=False)}")
    return report


def panel_from_long(frame: pd.DataFrame) -> Panel:
    """Pivot a long OHLCV frame into aligned matrices."""
    dates = pd.DatetimeIndex(np.sort(frame["date"].unique()))
    symbols = pd.Index(np.sort(frame["symbol"].astype(str).unique()), name="symbol")
    rows = dates.get_indexer(frame["date"])
    cols = symbols.get_indexer(frame["symbol"].astype(str))

    def fill(values: np.ndarray, empty: float) -> np.ndarray:
        out = np.full((len(dates), len(symbols)), empty)
        out[rows, cols] = values
        return out

    close = frame["close"].to_numpy(float)
    latest = frame.sort_values("date").groupby(frame["symbol"].astype(str)).last()
    return Panel(
        dates=dates,
        symbols=symbols,
        open=fill(frame["open"].to_numpy(float), np.nan),
        close=fill(close, np.nan),
        member=fill(frame["in_sp500"].to_numpy(float), 0.0) > 0,
        dollar_volume=fill(close * frame["volume"].to_numpy(float), np.nan),
        names=latest["security_name"].reindex(symbols),
        sectors=latest["sector"].reindex(symbols),
    )


def load_panel(path: str | Path, start: str = "2012-01-01") -> Panel:
    """Read the parquet file from ``start`` on (enough history for the first signal)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. See data/README.md for how to obtain it.")
    frame = pd.read_parquet(
        path, columns=PRICE_COLUMNS, filters=[("date", ">=", pd.Timestamp(start))]
    )
    frame["date"] = pd.to_datetime(frame["date"])
    return panel_from_long(frame)


def load_reference_series(path: str | Path) -> pd.DataFrame:
    """SPY total-return price and the 13-week T-bill yield (percent), indexed by date."""
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    missing = {"spy_adj_close", "tbill_yield"} - set(frame.columns)
    if missing:
        raise ValueError(f"reference file lacks columns: {sorted(missing)}")
    return frame
