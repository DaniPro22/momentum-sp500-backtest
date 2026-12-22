import numpy as np
import pandas as pd
import pytest

from momentum_backtest import metrics
from momentum_backtest.experiments import selection_returns
from momentum_backtest.montecarlo import (
    _simulate_chunk,
    exact_gross_moments,
    simulate_monkeys,
)


@pytest.fixture(scope="module")
def months():
    rng = np.random.default_rng(1)
    return [rng.normal(0.01, 0.08, n) for n in rng.integers(45, 60, 24)]


def series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)))


def test_simulation_matches_closed_form(months):
    result = simulate_monkeys(months, agents=400_000, seed=3)
    wealth = result.wealth(1.0, 0.0, len(months))
    mean, deviation = exact_gross_moments(months)
    assert wealth.mean() == pytest.approx(mean, rel=2e-3)
    assert wealth.std() == pytest.approx(deviation, rel=1e-2)


def test_every_stock_is_equally_likely():
    """With one stock at 100% and the rest flat, the hit rate must be k / n."""
    returns = np.zeros(50)
    returns[7] = 1.0
    log_growth, _ = _simulate_chunk([returns] * 2, 20, 200_000, np.random.SeedSequence(0))
    hits = np.round(np.expm1(log_growth) / 0.05).astype(int)
    p = 20 / 50
    assert (hits == 0).mean() == pytest.approx((1 - p) ** 2, abs=5e-3)
    assert (hits == 2).mean() == pytest.approx(p**2, abs=5e-3)


def test_result_does_not_depend_on_thread_count(months):
    one = simulate_monkeys(months, agents=120_000, workers=1)
    many = simulate_monkeys(months, agents=120_000, workers=4)
    np.testing.assert_array_equal(one.log_growth, many.log_growth)


def test_costs_are_a_constant_shift(months):
    result = simulate_monkeys(months, agents=1_000)
    ratio = result.wealth(1, 0.0046, 24) / result.wealth(1, 0.0, 24)
    np.testing.assert_allclose(ratio, (1 - 0.0046) ** 24)


def test_delisted_stocks_stay_in_the_random_universe(panel, strategy):
    returns = strategy.universe_returns()
    vanished = 0
    for m, (columns, values) in enumerate(returns, start=strategy.first):
        assert np.isfinite(values).all()
        vanished += np.isnan(panel.close[strategy.ends[m + 1], columns]).sum()
    assert vanished > 0
    assert len(selection_returns(strategy)) == len(returns)


def test_sortino_uses_all_days():
    r = series([0.02, -0.01, 0.03, -0.01])
    expected = np.mean(r) / np.sqrt((0.01**2 * 2) / 4) * np.sqrt(252)
    assert metrics.sortino(r) == pytest.approx(expected)


def test_drawdown_counts_a_loss_on_the_first_day():
    assert metrics.drawdown(series([-0.10, 0.05])).min() == pytest.approx(-0.10)


def test_capm_recovers_known_parameters():
    rng = np.random.default_rng(0)
    market = series(rng.normal(0.0004, 0.01, 50_000))
    asset = 0.0002 + 1.2 * market + series(rng.normal(0, 0.002, 50_000))
    fit = metrics.capm(asset, market)
    assert fit["beta"] == pytest.approx(1.2, abs=0.01)
    assert fit["alpha"] == pytest.approx(0.0002 * 252, abs=0.01)
    assert fit["alpha_t"] > 5


def test_bootstrap_of_identical_series_is_zero():
    r = series(np.random.default_rng(0).normal(0, 0.01, 300))
    table = metrics.bootstrap_vs_benchmark(r, r, draws=200)
    assert np.allclose(table[["estimate", "ci_low", "ci_high"]], 0)


def test_deflated_sharpe_penalises_more_trials():
    r = series(np.random.default_rng(0).normal(0.0005, 0.01, 2_000))
    spread = np.random.default_rng(1).normal(0, 0.01, 200)
    few = metrics.deflated_sharpe(r, spread[:5])
    many = metrics.deflated_sharpe(r, spread)
    assert many["hurdle_sharpe"] > few["hurdle_sharpe"]


def test_risk_free_rate_is_known_the_day_before():
    days = pd.bdate_range("2020-01-01", periods=3)
    daily = metrics.daily_risk_free(pd.Series([2.0, 5.0, 5.0], index=days), days)
    assert daily.iloc[1] == pytest.approx(1.02 ** (1 / 252) - 1)
