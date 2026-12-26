"""Audit linked decisions separately from the reported savings."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tutorial.albert_heijn_depot import DOCKS, imbalance
from tutorial.albert_heijn_joint import (
    BUDGET, FEE, PERIODS, REPS, SPECS, assignment, audit, charge, combine, credit_rules,
    expanded, intervals, metrics, network, resources,
)
from tutorial.albert_heijn_mixed import Visit
from tutorial.albert_heijn_paper import COST, historical_cost


def test_expansion_keeps_geometry_windows_and_all_baseline_groups():
    km, pm, base = network(0.81, True)
    new_km, new_pm, groups = expanded(0.81)
    np.testing.assert_array_equal(km, new_km)
    np.testing.assert_array_equal(pm, new_pm)
    assert set(base) < set(groups)
    assert max(map(len, groups)) == 4


def test_joint_program_on_two_stores():
    km = np.array([[0, 1, 50], [1, 0, 50], [50, 50, 0]], dtype=float)
    net = km, np.ones(2, dtype=bool), [(0,), (1,), (0, 1)]
    demand = intervals(np.full((REPS, PERIODS, 2), 3, dtype=int))
    seeds = [[Visit(0, 3, (0, 1), (0, 0, 1))]]
    results = dict(combine(net, demand, 4.5, seeds))
    assert list(results) == [spec[0] for spec in SPECS]
    cheapest = min(sum(c @ metrics(km, g, t)[:, 2] for t, _, g, c in v) for v in results.values())
    for name, visits in results.items():
        if name.startswith("budget"):
            cost = sum(c @ metrics(km, g, t)[:, 2] for t, _, g, c in visits)
            assert cost <= (1 + BUDGET) * cheapest + 1e-6
        audit(net, visits, demand)
        busy, loads = resources(net, visits, demand, 4.5)
        assert assignment(net, visits, 4.5) == busy.max() == 1
        assert loads.sum() == 72
        assert sum(sum(v.trucks) for v in visits) == 4


def test_conservative_return_type_and_one_credit_per_wave():
    visits = [Visit(t, 1, (0,), (1, 0)) for t in (0, 1)]
    for km, expected in ((10, 1), (100, 2)):
        net = np.array([[0., km], [km, 0.]]), [True], [(0,)]
        assert assignment(net, visits, 4.5) == expected
    train = np.zeros((2, PERIODS))
    train[:, 1] = 400
    rules = {(rule, h.shape[1]): h for rule, h in credit_rules(train)}
    test = train.copy()
    test[:, 0] = 100
    test[1, 1] = 0
    np.testing.assert_allclose(charge(test, rules["dla", 1]), [FEE - 200, FEE])
    np.testing.assert_allclose(charge(test, rules["vfa", 2]), [2 * FEE - 250, 2 * FEE - 50])
    np.testing.assert_allclose(charge(test, rules["hire", 0]), 0)


def test_results_are_selected_on_validation_and_scored_on_paper_basis():
    path = Path(__file__).resolve().parents[2] / "tutorial/albert_heijn_joint.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 42
    for panel in ("persistent", "shuffled"):
        for problem in (1, 2, 3):
            block = [r for r in rows if r["panel"] == panel and int(r["problem"]) == problem]
            assert len({r["policy"] for r in block}) == 7
            score = lambda r: float(r["validation_score"])
            assert [r for r in block if r["selected"] == "True"] == [min(block, key=score)]
            held = [r for r in block if r["held"] == "True"]
            assert held == [min((r for r in block if r["within_budget"] == "True"), key=score)]
            # The budget never sees E. Check the outcome against it here.
            assert float(held[0]["planned"]) < COST[problem-1, 4]
            for r in block:
                cost = historical_cost(float(r["km"]), float(r["minutes"]), (0.6, 50))
                assert cost == pytest.approx(float(r["planned"]))
                assert float(r["gap_pct"]) == pytest.approx(100 * (cost / COST[problem-1, 4] - 1))
                assert float(r["cvar90"]) >= float(r["operating"])
                assert float(r["imbalance"]) <= float(r["imbalance_at_opening"])
                assert int(r["fleet"]) <= int(r["fleet_at_opening"])


def test_manifest_reconstructs_distance_capacity_doors_and_vehicle_calendar():
    from collections import defaultdict

    from tutorial.albert_heijn_207 import hourly, panels

    directory = Path(__file__).resolve().parents[2] / "tutorial"
    with (directory / "albert_heijn_joint.csv").open() as file:
        summaries = {(r["panel"], r["problem"], r["policy"]): r for r in csv.DictReader(file)
                     if "True" in (r["selected"], r["held"]) or r["policy"] == "expanded"}
    schedules = defaultdict(list)
    with (directory / "albert_heijn_trips.csv").open() as file:
        for r in csv.DictReader(file):
            schedules[r["panel"], r["problem"], r["policy"]].append(r)
    assert 12 <= len(summaries) <= 18 and schedules.keys() == summaries.keys()
    demand = panels()
    km, pm, _ = expanded(0.8082690024403733)
    for key, jobs in schedules.items():
        summary = summaries[key]
        assert len(jobs) == int(summary["trips"])
        forecast = hourly(demand[key[0]][int(key[1])-1]).reshape(12, 6, 207).sum(axis=1)
        capacity = defaultdict(lambda: np.zeros(208, dtype=int))
        doors = defaultdict(int)
        loads = np.zeros((12, 8))
        calendar = defaultdict(list)
        distance = 0.0
        for job in jobs:
            group = tuple(int(s[1:])-1 for s in job["group"].split())
            order = tuple(int(s[1:])-1 for s in job["visit_order"].split())
            assert set(order) <= set(group)
            assert len(order) == 1 or sorted(order) == list(group)
            t = int(job["slot"])
            assert t % 2 == 0 or all(pm[i] for i in group)
            hour, minute = map(int, job["depart"].split(":"))
            offset = hour * 60 + minute - 360 * (t % 2)
            assert offset % 15 == 0 and 0 <= offset < 120
            doors[t, offset] += 1
            loads[t, offset // 15] += float(job["planned_load"])
            leave = hour * 60 + minute
            calendar[t // 2, int(job["truck"])].append((leave, leave + float(job["max_minutes"])))
            distance += sum(km[i, j] for i, j in zip((-1,) + order, order + (-1,)))
            capacity[t, int(job["coverage_slots"]), group][order[0] if len(order) == 1 else -1] += 2600
        assert distance == pytest.approx(float(summary["km"]))
        assert max(doors.values()) <= DOCKS
        assert imbalance(loads) == pytest.approx(float(summary["imbalance"]), abs=0.1)
        for trips in calendar.values():
            trips.sort()
            assert all(back <= leave for (_, back), (leave, _) in zip(trips, trips[1:]))
            assert trips[-1][1] <= 1440
        assert max(len({truck for d, truck in calendar if d == day}) for day in range(6)) \
            == int(summary["fleet"])
        covered = np.zeros_like(forecast)
        for (t, gap, group), available in capacity.items():
            slots = (t + np.arange(gap)) % 12
            covered[np.ix_(slots, group)] += 1
            load = forecast[slots][:, group].sum(axis=0)
            assert np.maximum(0, load - available[list(group)]).sum() <= available[-1]
        assert np.all(covered == 1)
