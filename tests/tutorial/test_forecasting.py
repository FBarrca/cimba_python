import numpy as np
import pytest

import cimba as cb
from tutorial.forecasting import HISTORY, WEEKS, DemandForecast, simulate


@pytest.mark.parametrize("first_days, expedited, lost", [
    # Same stock on Tuesday, same four-day total, different Wednesday.
    ([37, 33, 36, 26], [0, 1, 2], [6, 0, 0]),
    ([37, 33, 26, 36], [0, 1, 2], [0, 0, 0]),
    # Exactly 40 left on Tuesday. Wednesday is too late to expedite.
    ([30, 30, 45, 15], [0, 0, 1], [5, 5, 0]),
    # Below 60 on Monday and below 40 on Tuesday. Only one pallet can move.
    ([50, 40, 20, 10], [0, 1, 1], [10, 0, 0]),
])
def test_one_pallet_can_arrive_early_each_week(first_days, expedited, lost):
    orders = first_days + [32] * 24
    month = simulate(cb.inputs.trace(orders), replications=1)
    np.testing.assert_array_equal(month.expedited[:, 0], expedited)
    np.testing.assert_array_equal(month.lost[:, 0], lost)
    # Expediting changes timing but never increases total supply.
    available = 100 + 4 * 240
    np.testing.assert_array_equal(month.stock[:, 0], available - sum(orders) + np.array(lost))


@pytest.mark.parametrize("size", [1, 7])
def test_batched_forecast_matches_individual_months(size):
    forecast = DemandForecast(HISTORY)
    rngs = [np.random.default_rng(i) for i in range(size)]
    batch = forecast.generate_batch(rngs, 28)
    assert batch.shape == (size, 28)
    for i, row in enumerate(batch):
        np.testing.assert_array_equal(row, forecast.generate(np.random.default_rng(i), 28))


def test_the_point_forecast_and_sampled_months_favour_different_rules():
    forecast = DemandForecast(HISTORY)
    point = np.rint(forecast.fitted.forecast(7 * WEEKS))
    baseline = simulate(cb.inputs.trace(point), replications=1)
    months = simulate(cb.inputs.generated(forecast, record=True))

    # Stock carries over. With 32 orders per day the two rules rush one
    # and two pallets respectively, each adding €60 freight and €3 storage.
    np.testing.assert_array_equal(baseline.expedited[:, 0], [0, 1, 2])
    np.testing.assert_allclose(baseline.cost.mean(), [372.80, 435.80, 498.80])
    cost = months.cost.summary()
    assert (cost.count == 100_000).all()
    assert cost.mean.argmin() == 1
    lower, upper = cost.confidence_interval(0.95)
    initial = cb.Samples(months.cost[:, :1_000]).summary()
    early_lower, early_upper = initial.confidence_interval(0.95)
    assert np.all(upper - lower < early_upper - early_lower)
    change = months.cost.compare(a=0, b=1)
    assert change.count == 100_000
    assert change.confidence_interval(0.95)[1] < 0
    assert (months.lost[2] <= months.lost[1]).all()
    assert (months.lost[1] <= months.lost[0]).all()
    assert not np.array_equal(months.demand.prefix(0, 0), months.demand.prefix(0, 1))
    for r in (0, 3, 648, 735):
        path = months.demand.prefix(0, r)
        assert path.shape == (28,)
        assert np.all(path >= 0)
        np.testing.assert_array_equal(path, np.rint(path))
        for policy in (1, 2):
            np.testing.assert_array_equal(months.demand.prefix(policy, r), path)
        replay = simulate(months.demand.realization(0, r), replications=1)
        np.testing.assert_array_equal(replay.cost[:, 0], months.cost[:, r])
