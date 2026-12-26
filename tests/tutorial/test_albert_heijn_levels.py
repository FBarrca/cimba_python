"""Audit tactical decisions, online dispatch and the fee paid before orders arrive."""

import numpy as np
import pytest

from tutorial.albert_heijn import PERIODS, distance, simulate, weeks
from tutorial.albert_heijn_levels import FEE, choose, marginal_values, menu, shipment


def test_direct_shared_and_mixed_shipments():
    assert shipment(0, 3, (14, 10))[1:] == (0, 0, 1)
    assert shipment(0, 3, (18, 12))[1:] == (1, 1, 0)
    assert shipment(0, 3, (28, 12))[1:] == (1, 0, 1)
    assert shipment(0, 3, (0, 0)) == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        shipment(0, 3, (-1, 5))


def test_simultaneous_spills_ranked_by_value_and_credits_reset():
    routes = [(0, 1, (2,)), (0, 1, (1,)), (1, 1, (3,))]
    orders = np.zeros((2, 72, 5), dtype=int)
    orders[0, 0, 2] = 27
    orders[0, 0, 1] = 53
    orders[0, 6, 3] = 27
    short, long, later = (distance(g) for _, _, g in routes)
    extra, cost, used = simulate(routes, orders, np.zeros((PERIODS, 2)), FEE)
    np.testing.assert_array_equal(extra, [4, 0])
    np.testing.assert_array_equal(used, [2, 0])
    planned = short + long + later + 2 * FEE
    np.testing.assert_allclose(cost, [planned + 2 * long + 1.5 * (short + later), planned])


def test_keep_last_credit_for_later_longer_tour():
    routes = [(0, 1, (2,)), (1, 1, (1,))]
    orders = np.zeros((1, 72, 5), dtype=int)
    orders[0, 0, 2] = 53
    orders[0, 6, 1] = 27
    values = marginal_values(routes, orders)
    short, long = distance((2,)), distance((1,))
    np.testing.assert_allclose(values[0], [long, 0, 0])
    _, cost, used = simulate(routes, orders, values[:, :2])
    assert used[0] == 2
    assert cost[0] == pytest.approx(3.5 * short + 2 * long)
    orders[0, 6, 1] = 0  # actual second order changes, first decision stays fixed
    assert simulate(routes, orders, values[:, :2])[2][0] == 1


def test_contract_selection_and_new_test_batch():
    choices = menu(weeks(10, 52), weeks(11, 100))
    assert len(choices) == 49
    assert [choose(choices, fee)[1] for fee in (0, 60, 120, 180, 300)] == [3, 2, 1, 1, 0]
    best = choose(choices, FEE)
    assert best == ("Scenario", 1, "VFA")
    _, routes, hurdles = choices[best]
    test = weeks(21, 3000)
    _, cost, used = simulate(routes, test, hurdles, FEE)
    _, hire, _ = simulate(routes, test, hurdles[:, :0])
    assert used.mean() == pytest.approx(0.79, abs=0.005)
    assert (cost - hire).mean() == pytest.approx(-97.58, abs=0.005)


def test_shift_assignment_checks_loading_and_vehicle_conflicts():
    from tutorial.albert_heijn_fleet import DURATION, LIMIT, monday, solve

    loads = monday()
    assert loads == (18, 16, 9, 13)
    with pytest.raises(ValueError):
        solve(loads, 0, 0)
    for flex, weight, expected in [(1, 0, (4, 76)), (5, 0, (2, 56)), (5, 1, (2, 38))]:
        _, count, imbalance, starts, trucks, bins = solve(loads, flex, weight)
        assert (count, imbalance) == expected
        assert max(bins) <= LIMIT and sum(bins) == sum(loads)
        assert max(starts) <= flex
        for t in range(max(starts) + max(DURATION)):
            busy = [trucks[i] for i, start in enumerate(starts) if start <= t < start + DURATION[i]]
            assert len(set(busy)) == len(busy)
