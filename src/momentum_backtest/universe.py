"""Point-in-time investable universe."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Panel

LIQUIDITY_DAYS = 252
MIN_LIQUIDITY_DAYS = 126


def month_end_rows(dates: pd.DatetimeIndex) -> np.ndarray:
    """Row number of the last trading day of every month."""
    months = dates.to_period("M")
    return np.flatnonzero(np.r_[months[1:] != months[:-1], True])


def issuer_key(names: pd.Series) -> pd.Series:
    """Strip share-class wording so that, e.g., both Alphabet lines share a key."""
    key = names.astype("string").str.upper()
    for pattern in (
        r"\bCLASS\s+[A-Z0-9]+\b",
        r"\b(?:COMMON|CAPITAL)\s+STOCK\b|\bSTOCK\b|\bSHARES?\b",
        r"[^A-Z0-9]+",
    ):
        key = key.str.replace(pattern, " ", regex=True)
    key = key.str.split().str.join(" ")
    symbols = pd.Series(names.index.astype(str), index=names.index, dtype="string")
    return key.replace("", pd.NA).fillna(symbols)


def build_eligibility(
    panel: Panel, ends: np.ndarray, months: int = 13, dedupe: bool = True
) -> np.ndarray:
    """Eligibility at each month end (month ends x symbols).

    A stock qualifies at month t if it was an index member on every trading day of
    the previous ``months`` calendar months. Month t itself is never used. When an
    issuer has several listed classes, only the most traded one up to t-1 is kept.
    """
    starts = np.r_[0, ends[:-1] + 1]
    in_days = np.add.reduceat(panel.member.astype(np.int32), starts, axis=0)
    full = in_days == (ends - starts + 1)[:, None]

    eligible = np.zeros_like(full)
    for m in range(months, len(ends)):
        eligible[m] = full[m - months : m].all(axis=0)

    if dedupe:
        codes = pd.factorize(issuer_key(panel.names))[0]
        shared = np.flatnonzero(np.bincount(codes)[codes] > 1)
        for m in range(months, len(ends)):
            candidates = shared[eligible[m, shared]]
            if len(candidates) < 2:
                continue
            lag = ends[m - 1]
            window = panel.dollar_volume[max(0, lag - LIQUIDITY_DAYS + 1) : lag + 1, candidates]
            enough = np.isfinite(window).sum(axis=0) >= MIN_LIQUIDITY_DAYS
            traded = np.where(enough, np.nansum(window, axis=0), -1.0)
            seen: set[int] = set()
            # most traded first, alphabetical on ties
            for pos in np.lexsort((candidates, -traded)):
                column = candidates[pos]
                if codes[column] in seen:
                    eligible[m, column] = False
                seen.add(codes[column])
    return eligible
