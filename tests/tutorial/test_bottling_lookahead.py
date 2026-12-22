import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import cimba as cb  # noqa: E402
from tutorial.bottling import (  # noqa: E402
    CHANGEOVER, CHANGEOVER_COST, DEMAND, LOST_SALE, TANK)
from tutorial.bottling_forecast import fit  # noqa: E402
from tutorial.bottling_lookahead import (  # noqa: E402
    AHEAD, N, SAFETY_STOCK, SPEED, buffered_planner, imagine, pass_time, planner, rule, simulate,
    tanks)

MEAN = np.array(DEMAND)
STEADY = np.ones(N * (AHEAD + 1))


def test_selling_counts_storage_and_lost_sales():
    stock = np.full(N, 1000.0)
    cost = pass_time(stock, MEAN, STEADY, 0.0, 2.0, -1, 0.0)
    np.testing.assert_allclose(stock, 1000 - 2 * MEAN)
    assert cost == pytest.approx(2 * (1000 * N - MEAN.sum()))

    stock = np.full(N, 1000.0)
    stock[0] = 40.0                                 # one day of Cola for two days
    lost = pass_time(stock, MEAN, STEADY, 0.0, 2.0, -1, 0.0)
    others = 2 * (1000 * (N - 1) - MEAN[1:].sum())
    assert stock[0] == 0
    assert lost == pytest.approx(others + 20 + 40 * LOST_SALE)


def test_low_stock_costs_only_below_the_safety_stock():
    def cost(days_of_stock, low_stock):
        return pass_time(days_of_stock * MEAN, MEAN, STEADY, 0.0, 1.0, -1, 0.0, 5.0, low_stock)

    assert cost(8.0, 10.0) == cost(8.0, 0.0)
    # From three days to two is 2.5 days short on average.
    assert cost(3.0, 10.0) - cost(3.0, 0.0) == pytest.approx(10 * 2.5 * MEAN.sum())


def test_an_empty_drink_loses_sales_during_its_changeover():
    stock = np.full(N, 1000.0)
    stock[1] = 0.0
    ready, change = (imagine(stock.copy(), MEAN, STEADY, setup, 1, 1.0, 4.5, 9.5, 0.3)
                     for setup in (1, 0))
    assert change - ready > CHANGEOVER_COST + 0.9 * LOST_SALE * CHANGEOVER * MEAN[1]


def test_a_run_ends_at_the_target_cover():
    for demand in DEMAND:
        made = tanks(0.0, demand, 9.5) * TANK
        left = made - demand * made / SPEED
        assert 9.5 * demand <= left < 9.5 * demand + TANK
    assert tanks(1e6, 40.0, 9.5) == 1


def test_many_futures_beat_the_rule_and_one_average_future_does_not():
    models = fit()
    costs = [simulate(policy, models, 150).cost.values[0] for policy in (
        rule("No forecast"), planner(1, spread=0.0), planner(60),
        buffered_planner(**SAFETY_STOCK))]
    samples = cb.Samples(np.stack(costs))
    assert samples.compare(a=0, b=1).confidence_interval(0.95)[0] > 0
    assert samples.compare(a=0, b=2).confidence_interval(0.95)[1] < 0
    assert samples.compare(a=1, b=3).confidence_interval(0.95)[1] < 0
    assert samples.compare(a=3, b=2).confidence_interval(0.95)[1] < 0
