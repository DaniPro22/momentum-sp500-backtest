import pytest

from momentum_backtest.data import panel_from_long
from momentum_backtest.experiments import build_strategy
from momentum_backtest.synthetic import synthetic_long


@pytest.fixture(scope="session")
def frame():
    return synthetic_long()


@pytest.fixture(scope="session")
def panel(frame):
    return panel_from_long(frame)


@pytest.fixture(scope="session")
def strategy(panel):
    return build_strategy(panel, start="2014-01-01")
