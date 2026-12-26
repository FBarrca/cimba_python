"""Integration checks for the reconstructed 207-store comparison."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tutorial.albert_heijn_207 import (
    PERIODS, POLICIES, RADII, assess, audit, dispatch_rules, geography, hourly,
    intervals, opportunities, panels, reserve_saving, samples, schedules,
)
from tutorial.albert_heijn_paper import COST, MEANS, STORES, historical_cost


def test_reconstructed_forecasts_and_windows():
    for panel in panels().values():
        for p, week in enumerate(panel):
            hours = hourly(week)
            assert hours.shape == (6, 12, STORES)
            np.testing.assert_array_equal(hours.sum(axis=1), week)
            draws = samples(week, 800+p, True)
            np.testing.assert_array_equal(draws.sum(axis=0).reshape(6, 2, STORES).sum(axis=1), week)
            np.testing.assert_allclose(draws.mean(axis=(0, 2)).reshape(6, 2).sum(axis=1), MEANS[p])
            np.testing.assert_array_equal(intervals(draws)[11, 3], draws[:, [11, 0, 1]].sum(axis=1))
    for radius in RADII.values():
        km, pm, _ = geography(radius)
        np.testing.assert_allclose(km, km.T)
        assert np.all(np.diag(km) == 0) and 0 < pm.sum() < STORES


def test_end_to_end_and_manifest():
    week = panels()["persistent"][0]
    train = intervals(samples(week, 800, True))
    test = intervals(samples(week, 900, False))
    net = geography(RADII["regional"])
    for policy, visits in schedules(net, train):
        audit(net, visits, train)
        with pytest.raises(ValueError):
            audit(net, visits[:-1], train)
        if policy == "fixed":
            assert all(v.start % 2 == 0 and v.duration == 2 for v in visits)
        (km, minutes, planned), costs = assess(net, visits, test)
        assert planned == pytest.approx(historical_cost(km, minutes, (0.60, 50)))
        np.testing.assert_allclose(costs, opportunities(net, visits, test)[0])
        assert np.all(costs >= planned - 1e-6)


def test_online_reserve_uses_only_current_offer():
    train = np.zeros((100, PERIODS))
    train[:, 1] = 400
    rules = dispatch_rules(train, train)
    test = np.zeros((2, PERIODS))
    test[:, 0] = 100
    test[0, 1] = 400
    np.testing.assert_allclose(reserve_saving(test, rules["greedy"]), [50, 50])
    for name in ("dla", "vfa"):
        np.testing.assert_allclose(reserve_saving(test, rules[name]), [200, 0])


def test_report_covers_all_designs():
    path = Path(__file__).resolve().parents[2] / "tutorial/albert_heijn_207_results.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    keys = {(r["panel"], int(r["problem"]), r["network"], r["policy"]) for r in rows}
    assert len(keys) == len(rows) == 72
    assert keys == {(panel, p, network, policy) for panel in panels()
                    for p in (1, 2, 3) for network in RADII for policy in POLICIES}
    for r in rows:
        assert float(r["paper_E_cost"]) == COST[int(r["problem"])-1, 4]
        assert float(r["simulated"]) >= float(r["planned"])
        assert float(r["planned"]) == pytest.approx(
            0.6 * float(r["km"]) + 50 * float(r["minutes"]) / 60, abs=0.002)
