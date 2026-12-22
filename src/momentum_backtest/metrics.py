"""Performance statistics and their uncertainty."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def daily_risk_free(tbill_yield_pct: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    """Daily rate implied by an annual yield in percent, known the day before."""
    known = tbill_yield_pct.dropna().shift(1).reindex(index, method="ffill").bfill()
    return (1 + known / 100) ** (1 / TRADING_DAYS) - 1


def cagr(returns: pd.Series) -> float:
    return float((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1)


def volatility(returns: pd.Series) -> float:
    return float(returns.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(returns: pd.Series, rf: pd.Series | float = 0.0) -> float:
    excess = returns - rf
    return float(excess.mean() / excess.std(ddof=1) * np.sqrt(TRADING_DAYS))


def sortino(returns: pd.Series, rf: pd.Series | float = 0.0) -> float:
    """Mean excess return over downside deviation.

    Downside deviation is the root mean square of the shortfalls across *all* days,
    not the standard deviation of the losing days.
    """
    excess = returns - rf
    downside = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))


def drawdown(returns: pd.Series) -> pd.Series:
    wealth = (1 + returns).cumprod()
    return wealth / np.maximum(wealth.cummax(), 1.0) - 1


def newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int = 21) -> dict[str, float]:
    """OLS of y on a constant and x with Bartlett-kernel HAC standard errors."""
    design = np.column_stack([np.ones(len(x)), x])
    bread = np.linalg.inv(design.T @ design)
    coef = bread @ design.T @ y
    scores = design * (y - design @ coef)[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    errors = np.sqrt(np.diag(bread @ meat @ bread))
    return {
        "alpha": float(coef[0]),
        "beta": float(coef[1]),
        "alpha_t": float(coef[0] / errors[0]),
        "beta_se": float(errors[1]),
    }


def capm(returns: pd.Series, benchmark: pd.Series, rf: pd.Series | float = 0.0) -> dict:
    """Jensen's alpha (annualised, arithmetic) and beta with robust t-statistic."""
    fit = newey_west_ols((returns - rf).to_numpy(), (benchmark - rf).to_numpy())
    fit["alpha"] *= TRADING_DAYS
    return fit


def summary(returns: pd.Series, benchmark: pd.Series, rf: pd.Series | float = 0.0) -> pd.Series:
    fit = capm(returns, benchmark, rf) if not returns.equals(benchmark) else {}
    active = returns - benchmark
    tracking = active.std(ddof=1) * np.sqrt(TRADING_DAYS)
    worst = float(drawdown(returns).min())
    return pd.Series(
        {
            "CAGR": cagr(returns),
            "Volatility": volatility(returns),
            "Sharpe": sharpe(returns, rf),
            "Sortino": sortino(returns, rf),
            "Max drawdown": worst,
            "Calmar": cagr(returns) / abs(worst),
            "Beta": fit.get("beta", 1.0),
            "Alpha": fit.get("alpha", 0.0),
            "Alpha t-stat": fit.get("alpha_t", np.nan),
            "Tracking error": tracking if fit else 0.0,
            "Information ratio": active.mean() * TRADING_DAYS / tracking if fit else np.nan,
        }
    )


def compound(returns: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Compound daily returns into calendar periods ('ME', 'QE', 'YE')."""
    return (1 + returns).resample(rule).prod() - 1


def stationary_bootstrap_rows(
    n: int, draws: int, mean_block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis-Romano resampling: random-length blocks, wrapped around the sample."""
    rows = np.empty((draws, n), dtype=np.int64)
    rows[:, 0] = rng.integers(0, n, draws)
    restart = rng.random((draws, n)) < 1 / mean_block
    fresh = rng.integers(0, n, (draws, n))
    for t in range(1, n):
        rows[:, t] = np.where(restart[:, t], fresh[:, t], (rows[:, t - 1] + 1) % n)
    return rows


def bootstrap_vs_benchmark(
    returns: pd.Series,
    benchmark: pd.Series,
    rf: pd.Series | float = 0.0,
    draws: int = 5_000,
    mean_block: float = 21,
    seed: int = 7,
) -> pd.DataFrame:
    """Paired bootstrap of the Sharpe and CAGR gaps. Rows: estimate, CI and P(gap > 0)."""
    rng = np.random.default_rng(seed)
    a, b = returns.to_numpy(), benchmark.to_numpy()
    free = np.broadcast_to(np.asarray(rf, dtype=float), a.shape)
    gaps = np.empty((draws, 2))
    for start in range(0, draws, 500):
        rows = stationary_bootstrap_rows(len(a), min(500, draws - start), mean_block, rng)
        stat = []
        for series in (a, b):
            sample = series[rows]
            excess = sample - free[rows]
            ratio = excess.mean(axis=1) / excess.std(axis=1, ddof=1) * np.sqrt(TRADING_DAYS)
            growth = np.exp(np.log1p(sample).mean(axis=1) * TRADING_DAYS) - 1
            stat.append((ratio, growth))
        gaps[start : start + len(rows), 0] = stat[0][0] - stat[1][0]
        gaps[start : start + len(rows), 1] = stat[0][1] - stat[1][1]
    estimate = [sharpe(returns, rf) - sharpe(benchmark, rf), cagr(returns) - cagr(benchmark)]
    low, high = np.percentile(gaps, [2.5, 97.5], axis=0)
    return pd.DataFrame(
        {"estimate": estimate, "ci_low": low, "ci_high": high, "p_positive": (gaps > 0).mean(0)},
        index=["Sharpe gap", "CAGR gap"],
    )


def deflated_sharpe(excess: pd.Series, trial_sharpes: np.ndarray) -> dict[str, float]:
    """Bailey and Lopez de Prado (2014) deflated Sharpe ratio.

    ``trial_sharpes`` are the *per-period* Sharpe ratios of every configuration
    tried. Returns the Sharpe expected from the best of that many skill-less trials
    and the probability that the true Sharpe exceeds it.
    """
    trials = np.asarray(trial_sharpes, dtype=float)
    n = len(trials)
    euler = 0.5772156649
    hurdle = trials.std(ddof=1) * (
        (1 - euler) * stats.norm.ppf(1 - 1 / n) + euler * stats.norm.ppf(1 - 1 / (n * np.e))
    )
    observed = excess.mean() / excess.std(ddof=1)
    skew, kurt = stats.skew(excess), stats.kurtosis(excess, fisher=False)
    variance = 1 - skew * observed + (kurt - 1) / 4 * observed**2
    score = (observed - hurdle) * np.sqrt(len(excess) - 1) / np.sqrt(variance)
    scale = np.sqrt(TRADING_DAYS)
    return {
        "observed_sharpe": float(observed * scale),
        "hurdle_sharpe": float(hurdle * scale),
        "probability": float(stats.norm.cdf(score)),
    }
