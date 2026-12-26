"""Accounting and route feasibility checks for the regional Renault case."""

import numpy as np
import pytest

from tutorial import renault as r


def test_regional_subset():
    assert r.PLANS == ("210712", "210713", "210714")
    assert r.FLOWS.shape == (3, 36, 19)
    assert len(set(r.DATA["suppliers"])) == 35
    assert np.all(r.FLOWS[0, 1:].sum(axis=1) > 0)
    assert np.all(np.diff(r.KM[0]) >= 0)
    assert max(r.KM[0]) == 196 and max(r.HOURS[0]) <= r.MAX_HOURS
    assert r.FLOWS[:, 0].sum(axis=1).tolist() == [1082, 575, 552]
    assert r.FLOWS[:, 1:].sum(axis=(1, 2)).tolist() == [647, 645, 661]
    assert r.CAPACITY == 260


def test_inventory_and_cost_balance():
    rows, results = r.study()
    assert len(rows) == 27
    for i, (scenario, _, _) in enumerate(rows):
        demand = r.FLOWS[scenario, 1:].sum()
        assert results.shipped[i, 0] + results.substitutes[i, 0] == demand + results.ending[i, 0]
        assert results.shipped[i, 0] <= r.FLOWS[scenario, 0].sum()
        assert results.substitutes[i, 0] >= (38, 120, 41)[scenario]
        assert results.shortage[i, 0] == 201 * results.substitutes[i, 0]
        assert results.cost[i, 0] == results.freight[i, 0] + results.shortage[i, 0] + results.excess[i, 0]
    assert results.cost.values[::3].ravel().tolist() == [
        45326, 32611, 26798, 93611, 79172, 95294, 78006, 75076, 112794]


def test_daily_ledger():
    for horizon, nights in [(3, 11), (5, 30)]:
        loads, closing = r.ledger(2, horizon)
        depot = 0
        stock = np.zeros(r.N - 1)
        for day in range(r.DAYS):
            depot += r.FLOWS[2, 0, day]
            assert np.all(loads[day] >= 0) and loads[day].sum() <= depot
            depot = min(depot - loads[day].sum(), r.LIMIT[0, day])
            stock = np.maximum(0, stock - r.FLOWS[2, 1:, day]) + loads[day]
            np.testing.assert_array_equal(stock, closing[day])
        over = np.maximum(0, closing - r.LIMIT[1:].T)
        assert over.sum() == nights
        assert over[:, r.DATA["suppliers"].index("28610400")].sum() == nights - 11


def test_consolidation_keeps_manifests_and_covers_each_stop_once():
    pytest.importorskip("pyomo")
    pytest.importorskip("highsbox")
    from tutorial.renault_solver import ROUTES, solve

    result = solve()
    assert result.cost.values.ravel().tolist() == [75504, 73251, 111271]
    for i, horizon in enumerate((1, 3, 5)):
        loads = result.deliveries.trial(i, 0)[1].reshape(r.DAYS, -1)
        np.testing.assert_array_equal(loads, r.ledger(2, horizon)[0])
        times = result.departure.trial(i, 0)[1]
        selected = result.selected.trial(i, 0)[1]
        visits = np.zeros_like(loads)
        total = 0
        for day, route in zip(times.astype(int), selected.astype(int), strict=True):
            cost, stops = ROUTES[route]
            legs = list(zip((0,) + stops, stops))
            assert 1 <= len(stops) <= 3
            assert sum(r.HOURS[a, b] for a, b in legs) <= 10
            assert sum(loads[day, s - 1] for s in stops) <= 260
            assert cost == 150 + 40 * len(stops) + sum(r.KM[a, b] for a, b in legs)
            total += cost
            for s in stops:
                visits[day, s - 1] += 1
        np.testing.assert_array_equal(visits, loads > 0)
        assert total == result.freight[i, 0]
