"""Audit the 15-minute depot schedule independently of the weekly plan."""

from itertools import product

import numpy as np
import pytest

from tutorial import albert_heijn_depot as depot
from tutorial.albert_heijn_depot import (
    BALANCE, LEASE, WINDOW, Trip, calendar, clock, imbalance, lower_bound, profile, schedule,
    simultaneous,
)
from tutorial.albert_heijn_joint import ALPHA, cvar


def brute_force(jobs):
    best = np.inf
    for starts in product(range(WINDOW), repeat=len(jobs)):
        counts = np.zeros((12, WINDOW), dtype=int)
        for job, b in zip(jobs, starts):
            counts[job.slot, b] += 1
        if counts.max() > depot.DOCKS:
            continue
        fleet, _ = calendar(jobs, starts)
        best = min(best, LEASE * fleet + BALANCE * imbalance(profile(jobs, starts)))
    return best


def test_schedule_matches_exhaustive_search_on_a_small_shift(monkeypatch):
    monkeypatch.setattr(depot, "DOCKS", 1)
    # Two morning trips and one afternoon trip on Monday. Store 0's truck takes 9 hours.
    jobs = [Trip(0, 0, 0, 540.0, 20.0), Trip(0, 1, 0, 200.0, 12.0), Trip(1, 2, 0, 300.0, 16.0)]
    result = schedule(jobs)
    assert LEASE * result.fleet + BALANCE * result.imbalance == pytest.approx(brute_force(jobs))
    # One door forces different bins for the two morning trucks.
    assert result.starts[0] != result.starts[1]


def test_calendar_never_double_books_and_uses_the_peak_overlap():
    rng = np.random.default_rng(7)
    jobs = [Trip(int(t), i, 0, float(rng.uniform(180, 480)), 10.0)
            for i, t in enumerate(rng.integers(0, 12, 60))]
    starts = [int(b) for b in rng.integers(0, WINDOW, len(jobs))]
    fleet, trucks = calendar(jobs, starts)
    peak = 0
    for j, job in enumerate(jobs):
        day, now = job.slot // 2, clock(job.slot, starts[j])
        same = [k for k, o in enumerate(jobs) if o.slot // 2 == day]
        active = [k for k in same if clock(jobs[k].slot, starts[k]) <= now <
                  clock(jobs[k].slot, starts[k]) + jobs[k].minutes]
        peak = max(peak, len(active))
        # Trips sharing a truck on one day must not overlap.
        assert len({trucks[k] for k in active}) == len(active)
    assert fleet == peak


def test_staggering_reaches_its_bounds_when_doors_are_plentiful():
    jobs = [Trip(t, t * 10 + i, 0, 240.0, 13.0) for t in range(12) for i in range(8)]
    result = schedule(jobs)
    fleet_bound, spread_bound = lower_bound(jobs)
    assert result.fleet == fleet_bound == 8
    assert result.imbalance == pytest.approx(spread_bound) == 0
    assert simultaneous(jobs).imbalance > 0


def test_cvar_matches_the_rockafellar_uryasev_minimum():
    costs = np.random.default_rng(3).gamma(4, 50, 100)
    grid = np.linspace(costs.min(), costs.max(), 20001)
    formula = min(eta + np.maximum(costs - eta, 0).mean() / (1 - ALPHA) for eta in grid)
    assert cvar(costs) == pytest.approx(formula, rel=1e-4)
    assert cvar(costs) >= costs.mean()
    with pytest.raises(ValueError):
        cvar(costs[:15])
