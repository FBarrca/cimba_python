import numpy as np
import pytest

import cimba as cb
from tutorial.joint_forecasting import HISTORY, Base, JointForecast, hub_premium, simulate


@pytest.mark.parametrize("south_peak, hub_km, hub_delay, hub_cost", [
    (0, 40, 15, 980),
    (1, 80, 0, 940),
])
def test_only_the_timing_of_souths_peak_changes(south_peak, hub_km, hub_delay, hub_cost):
    north = [115] + [85] * 19
    south = [85] * 20
    south[south_peak] = 115
    month = simulate(cb.inputs.trace(north), cb.inputs.trace(south), replications=1)
    np.testing.assert_array_equal(month.outsourced[:, 0], [30, 0, 0, 0])
    np.testing.assert_array_equal(month.delay_days[:, 0], [0, 15, 15, hub_delay])
    np.testing.assert_array_equal(month.empty_km[:, 0], [0, 0, 0, hub_km])
    np.testing.assert_array_equal(month.cost[:, 0], [360, 960, 960, hub_cost])


def test_first_friday_backlog_carries_over_to_monday():
    north = [75] * 20
    south = [75] * 20
    north[4], south[4] = 115, 112
    month = simulate(cb.inputs.trace(north), cb.inputs.trace(south), replications=1)
    np.testing.assert_array_equal(month.delay_days[:, 0], [0, 12, 15, 12])
    np.testing.assert_array_equal(month.outsourced[:, 0], [27, 0, 0, 0])


def test_final_friday_contractor_clears_the_backlog_after_the_van():
    north = cb.inputs.trace([100] * 18 + [135, 105])
    south = cb.inputs.trace([100] * 20)
    month = simulate(north, south, replications=1)
    np.testing.assert_array_equal(month.delay_days[:, 0], [0, 5, 35, 20])
    np.testing.assert_array_equal(month.outsourced[:, 0], [40, 0, 40, 10])
    np.testing.assert_array_equal(month.cost[:, 0], [480, 920, 1520, 1140])


def test_matching_histories_give_matching_paths():
    history = np.column_stack((HISTORY[:, 0], HISTORY[:, 0]))
    forecast = JointForecast(history)
    path = forecast.generate(np.random.default_rng(42), 20)
    assert path.shape == (20, 2)
    np.testing.assert_array_equal(path[:, 0], path[:, 1])


def test_joint_forecast_changes_the_choice_of_base_at_one_euro_per_km():
    forecast = JointForecast(HISTORY)
    orders = cb.inputs.generated(forecast, columns=("north", "south"))
    joint = simulate(orders["north"], orders["south"])
    independent = simulate(cb.inputs.generated(forecast.north),
                           cb.inputs.generated(forecast.south))

    assert joint.both_busy.mean()[0] > independent.both_busy.mean()[0]
    assert hub_premium(joint, 1.00).confidence_interval(0.95)[0] > 0
    assert hub_premium(independent, 1.00).confidence_interval(0.95)[1] < 0
    for months in (joint, independent):
        cost = months.cost.summary()
        lower, upper = cost.confidence_interval(0.95)
        assert (cost.count == 10_000).all()
        assert cost.mean.argmin() == Base.HUB
        assert (lower < cost.mean).all() and (cost.mean < upper).all()
        change = months.cost.compare(a=Base.NORTH, b=Base.HUB)
        assert change == hub_premium(months, 0.50)
        assert change.confidence_interval(0.95)[1] < 0
        for r in (0, 1, 3):
            north = months.north.prefix(0, r)
            south = months.south.prefix(0, r)
            assert north.shape == south.shape == (20,)
            for base in Base:
                np.testing.assert_array_equal(months.north.prefix(base, r), north)
                np.testing.assert_array_equal(months.south.prefix(base, r), south)
                assert months.both_busy[base, r] == ((north > 100) & (south > 100)).sum()
