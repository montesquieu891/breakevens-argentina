import pytest

from src import backtest as bt
from src import curves_breakeven as cb
from src import data_loader as dl
from src import macro_surprises as ms


@pytest.fixture(scope="session")
def md():
    return dl.load("cache")


@pytest.fixture(scope="session")
def snaps(md):
    return cb.build_history(md)


@pytest.fixture(scope="session")
def hist(md, snaps):
    return ms.gap_history(md, snaps)


@pytest.fixture(scope="session")
def result(md, snaps, hist):
    return bt.run(md, snaps, hist, extras=False)
