"""Point-in-time momentum backtest on the S&P 500."""

from .config import BacktestConfig, SignalConfig
from .data import Panel, load_panel, load_reference_series
from .engine import BacktestResult, run_backtest
from .signals import build_scores, select_top
from .universe import build_eligibility, month_end_rows

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "Panel",
    "SignalConfig",
    "build_eligibility",
    "build_scores",
    "load_panel",
    "load_reference_series",
    "month_end_rows",
    "run_backtest",
    "select_top",
]
