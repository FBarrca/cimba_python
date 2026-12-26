"""Cross-check mixed bookings independently of the cyclic optimizer."""

from itertools import product

import numpy as np
import pytest

from tutorial.albert_heijn_mixed import (
    CAPACITY, GAP, PERIODS, PREMIUM, Visit, book, evaluate, optimize, prices, replay, weeks,
)


def test_two_stage_bookings_against_unpruned_enumeration():
    orders = np.array([[14, 10], [18, 12], [28, 12], [0, 0]])
    rates = prices((0, 3))
    # No order exceeds 2 trucks in total. Overbooking more of any type
    # cannot help. Enumerate both stages without the solver's residual rule.
    counts = np.array(list(product(range(3), repeat=3)))

    def feasible(row, trucks):
        direct_a, direct_b, shared = trucks
        a, b = row
        return max(0, a - 26 * direct_a) + max(0, b - 26 * direct_b) <= 26 * shared

    for risk in (False, True):
        scores = []
        for booked in counts:
            if not feasible(orders.mean(axis=0), booked):
                continue
            hire = [min(add @ rates for add in counts if feasible(row, booked + add))
                    for row in orders]
            scores.append(booked @ rates + (PREMIUM * np.mean(hire) if risk else 0))
        score, solution = book(orders, rates, risk)
        assert feasible(orders.mean(axis=0), solution)
        assert score == pytest.approx(min(scores))


def test_committed_shared_truck_and_cheapest_extra_direct_trip():
    history = np.zeros((3, 72, 5), dtype=int)
    history[:, 0, 0] = [14, 18, 0]
    history[:, 0, 3] = [10, 12, 0]
    visit = Visit(0, 1, (0, 3), (0, 0, 1))
    direct, _, shared = prices(visit.stores)
    np.testing.assert_allclose(replay([visit], history),
                               [shared, shared + PREMIUM * direct, shared])


def test_full_week_reconciles_cost_and_all_store_hours():
    history = weeks(10, 52)
    det_score, baseline = optimize(history)
    risk_score, candidate = optimize(history, risk=True)
    assert det_score == pytest.approx(7692.42, abs=0.005)
    assert risk_score == pytest.approx(8914.07, abs=0.005)
    for visits in (baseline, candidate):
        coverage = np.zeros((PERIODS, 5), dtype=int)
        for t, d, stores, trucks in visits:
            assert 1 <= d <= GAP
            slots = np.arange(t, t + d) % PERIODS
            coverage[np.ix_(slots, stores)] += 1
            by_slot = history.reshape(len(history), PERIODS, 6, 5)
            mean = by_slot[:, slots].sum(axis=(1, 2)).mean(axis=0)[list(stores)]
            remaining = np.maximum(0, mean - CAPACITY * np.array(trucks[:-1]))
            assert remaining.sum() <= CAPACITY * trucks[-1] + 1e-8
        assert np.all(coverage == 1)
        regular, hire = evaluate(visits, history)
        np.testing.assert_allclose(replay(visits, history), regular + hire)
    assert replay(candidate, history).mean() == pytest.approx(risk_score)
    assert risk_score <= replay(baseline, history).mean()
    for profile, expected in enumerate((-87.81, -79.81, -51.50), 1):
        test = weeks(200 + profile, 3000, problem=profile)
        change = replay(candidate, test) - replay(baseline, test)
        assert change.mean() == pytest.approx(expected, abs=0.005)
