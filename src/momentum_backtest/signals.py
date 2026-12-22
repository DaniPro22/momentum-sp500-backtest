"""Momentum score and portfolio selection."""

from __future__ import annotations

import numpy as np

from .config import SignalConfig
from .data import Panel

VOL_DAYS = 252


def zscore(values: np.ndarray) -> np.ndarray:
    """Cross-sectional z-score that ignores NaN (sample standard deviation)."""
    spread = np.nanstd(values, ddof=1)
    if not spread > 1e-12:
        return np.where(np.isfinite(values), 0.0, np.nan)
    return (values - np.nanmean(values)) / spread


def build_scores(
    panel: Panel, ends: np.ndarray, eligible: np.ndarray, config: SignalConfig
) -> np.ndarray:
    """Average z-score across horizons (month ends x symbols), NaN if not rankable.

    Row m only reads prices up to month end m - skip.
    """
    scores = np.full(eligible.shape, np.nan)
    first = config.skip + max(config.horizons)
    for m in range(max(first, config.membership_months), len(ends)):
        recent = panel.close[ends[m - config.skip]]
        past = [panel.close[ends[m - config.skip - h]] for h in config.horizons]
        usable = eligible[m] & np.isfinite(recent) & np.all(np.isfinite(past), axis=0)
        if usable.sum() < 2:
            continue
        returns = [np.where(usable, np.log(recent / p), np.nan) for p in past]
        if config.risk_adjusted:
            stop = ends[m - config.skip] + 1
            window = np.log(panel.close[max(0, stop - VOL_DAYS - 1) : stop][:, usable])
            vol = np.full(len(usable), np.nan)
            vol[usable] = np.nanstd(np.diff(window, axis=0), axis=0, ddof=1) * np.sqrt(252)
            returns = [r / vol for r in returns]
        scores[m] = np.mean([zscore(r) for r in returns], axis=0)
    return scores


def select_top(scores: np.ndarray, top_n: int) -> list[np.ndarray]:
    """Column numbers of the ``top_n`` best scores per row, best first.

    Ties go to the lower column number, i.e. alphabetical order. Rows with fewer
    than ``top_n`` ranked names return an empty selection.
    """
    picks = []
    for row in scores:
        ranked = np.flatnonzero(np.isfinite(row))
        if len(ranked) < top_n:
            picks.append(np.empty(0, dtype=int))
            continue
        order = np.lexsort((ranked, -row[ranked]))
        picks.append(ranked[order[:top_n]])
    return picks
