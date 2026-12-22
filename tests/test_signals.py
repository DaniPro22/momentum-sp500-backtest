import numpy as np
import pandas as pd
import pytest

from momentum_backtest.config import SignalConfig
from momentum_backtest.data import validate_long
from momentum_backtest.experiments import build_strategy
from momentum_backtest.signals import build_scores, select_top
from momentum_backtest.universe import build_eligibility, issuer_key, month_end_rows


def test_validation_accepts_clean_and_rejects_broken_data(frame):
    assert validate_long(frame)["bad_rows"].sum() == 0
    broken = frame.copy()
    broken.loc[5, "high"] = broken.loc[5, "low"] / 2
    with pytest.raises(ValueError, match="validation failed"):
        validate_long(broken)


def test_month_ends_match_pandas(panel):
    expected = pd.Series(panel.dates, index=panel.dates).groupby(panel.dates.to_period("M")).max()
    assert list(panel.dates[month_end_rows(panel.dates)]) == list(expected)


def test_score_matches_a_by_hand_computation(panel, strategy):
    m = strategy.first
    close = panel.close[strategy.ends]
    names = np.flatnonzero(np.isfinite(strategy.scores[m]))
    r12 = np.log(close[m - 1, names] / close[m - 13, names])
    r6 = np.log(close[m - 1, names] / close[m - 7, names])
    z = [(r - r.mean()) / r.std(ddof=1) for r in (r12, r6)]
    np.testing.assert_allclose(strategy.scores[m, names], (z[0] + z[1]) / 2)


def test_no_look_ahead(panel, strategy):
    """Erasing everything after t-1 must not change the ranking at t."""
    config = SignalConfig()
    for m in (strategy.first, strategy.first + 10, len(strategy.ends) - 2):
        known = panel.truncate(strategy.ends[m - 1])
        ends = np.append(month_end_rows(known.dates), len(known.dates) - 1)
        eligible = np.vstack([strategy.eligible[:m], strategy.eligible[m]])
        scores = build_scores(known, ends, eligible, config)
        np.testing.assert_allclose(scores[m], strategy.scores[m])


def test_eligibility_uses_only_the_previous_thirteen_months(panel):
    ends = month_end_rows(panel.dates)
    eligible = build_eligibility(panel, ends, dedupe=False)
    for m in (13, 30, 50):
        rows = slice(ends[m - 14] + 1 if m > 13 else 0, ends[m - 1] + 1)
        np.testing.assert_array_equal(eligible[m], panel.member[rows].all(axis=0))
    assert not eligible[:13].any()


def test_only_one_share_class_survives(panel):
    keys = issuer_key(panel.names)
    assert keys["S020"] == keys["S021"]
    eligible = build_eligibility(panel, month_end_rows(panel.dates))
    assert (eligible[13:, [20, 21]].sum(axis=1) == 1).all()


def test_ties_are_broken_alphabetically():
    picks = select_top(np.array([[1.0, 2.0, 2.0, np.nan, 0.0], [np.nan] * 5]), 2)
    assert picks[0].tolist() == [1, 2]
    assert len(picks[1]) == 0


def test_variations_change_the_portfolio(panel, strategy):
    other = build_strategy(panel, SignalConfig(risk_adjusted=True), start="2014-01-01")
    assert any(set(a) != set(b) for a, b in zip(strategy.selections, other.selections, strict=True))
