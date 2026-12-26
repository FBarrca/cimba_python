"""Check the published schedule example and the independent teaching model."""

from itertools import combinations

import numpy as np
import pytest

from tutorial.albert_heijn import (
    BUFFERS, CAPACITY, GAP, PERIODS, cycle, distance, forecasts, partitions, plan,
    replay, volumes, weeks,
)


def test_paper_figure_three():
    # Example 1, seven periods. Only the six displayed arcs are available.
    cost = np.full((7, 3), np.inf)
    for t, d in [(0, 2), (2, 2), (4, 3), (1, 2), (3, 3), (6, 2)]:
        cost[t, d - 1] = 1
    assert cycle(cost, 3) == (3, ((0, 2), (2, 2), (4, 3)))
    cost[0, 1] = np.inf
    assert cycle(cost, 3) == (3, ((1, 2), (3, 3), (6, 2)))


def test_shortest_cycle_against_subsets():
    cost = np.random.default_rng(42).uniform(size=(7, 3))
    scores = []
    for n in range(1, 8):
        for times in combinations(range(7), n):
            gaps = np.diff((*times, times[0] + 7))
            if max(gaps) <= 3:
                scores.append(sum(cost[t, d - 1] for t, d in zip(times, gaps)))
    assert cycle(cost, 3)[0] == pytest.approx(min(scores))


def test_wraparound_and_spillover_boundaries():
    history = np.zeros((5, 72, 5), dtype=int)
    history[:, 0, 0] = [0, 25, 26, 51, 52]
    history[:, -1, 1] = 1
    group = (0, 1)
    np.testing.assert_array_equal(volumes(history, group, 10, 3), [1, 26, 27, 52, 53])
    extra, cost = replay([(10, 3, group)], history)
    np.testing.assert_array_equal(extra, [0, 0, 1, 1, 2])
    np.testing.assert_allclose(cost, distance(group) * (1 + 1.5 * extra))


def test_partition_and_weekly_coverage():
    stats = forecasts(weeks(10, 52))
    assert len(set(partitions(range(5)))) == 26
    for z in BUFFERS:
        coverage = np.zeros((PERIODS, 5), dtype=int)
        for t, d, group in plan(stats, z):
            assert 1 <= d <= GAP
            mean, sd = stats[group][t, d - 1]
            assert mean + z * sd <= CAPACITY
            for period in range(t, t + d):
                coverage[period % PERIODS, list(group)] += 1
        assert np.all(coverage == 1)


def test_validation_and_paired_test_results():
    stats = forecasts(weeks(10, 52))
    validation, test = weeks(11, 100), weeks(12, 500)
    routes = [plan(stats, z) for z in BUFFERS]
    scores = [replay(r, validation)[1].mean() for r in routes]
    assert BUFFERS[np.argmin(scores)] == 0.5
    fixed = plan(stats, 0, fixed=True)
    assert all(t % 2 == 0 and d == 2 for t, d, _ in fixed)
    observed = [replay(r, test)[1].mean() for r in (fixed, routes[0], routes[1])]
    np.testing.assert_allclose(observed, [12410.5, 9854.0, 9655.8], atol=0.05)


def test_standby_is_consumed_once_and_resets_each_week():
    from tutorial.albert_heijn import continuation

    history = np.zeros((2, 72, 5), dtype=int)
    history[:, 0, 2] = 27
    history[:, 6, 1] = 27
    routes = [(0, 1, (2,)), (1, 1, (1,))]
    short, long = distance((2,)), distance((1,))
    ahead = continuation(routes, history)
    assert ahead[0] == pytest.approx(long)
    assert ahead[1] == 0
    extra, greedy = replay(routes, history, np.zeros(PERIODS))
    np.testing.assert_array_equal(extra, [2, 2])
    np.testing.assert_allclose(greedy, 2 * short + 2.5 * long)
    np.testing.assert_allclose(replay(routes, history, ahead)[1], 2.5 * short + 2 * long)
    # The learned rule cannot see that the later spill vanishes in the live week.
    history[:, 6, 1] = 26
    np.testing.assert_allclose(replay(routes, history, ahead)[1], 2.5 * short + long)


def test_dispatch_policies_on_held_out_weeks():
    from tutorial.albert_heijn import continuation

    training = weeks(10, 52)
    routes = plan(forecasts(training), 0.5)
    hurdle = np.full(PERIODS, 200.0)
    hurdle[-1] = 0
    policies = [np.zeros(PERIODS), hurdle, continuation(routes, training)]
    for history, expected in [(weeks(12, 500), [9453.34, 9416.89, 9420.12]),
                              (weeks(13, 500, 0.35), [9909.72, 9862.04, 9865.94])]:
        actual = [replay(routes, history, h)[1].mean() for h in policies]
        np.testing.assert_allclose(actual, expected, atol=0.005)


def test_published_comparisons_and_rounding_bound():
    from tutorial.albert_heijn_paper import ROUTES_E, audit

    lower, savings = audit()
    np.testing.assert_array_equal(lower, [610, 623, 614])
    assert np.all(lower <= ROUTES_E)
    np.testing.assert_allclose(savings.mean(axis=0), [16.98, 6.75], atol=0.005)


def test_scenario_cost_matches_independent_dispatch_accounting():
    training = weeks(10, 52)
    stats = forecasts(training)
    routes = plan(stats, 0, scenarios=training)
    coverage = np.zeros((PERIODS, 5), dtype=int)
    total = np.zeros(len(training))
    for t, d, group in routes:
        assert stats[group][t, d - 1, 0] <= CAPACITY
        load = np.zeros(len(training))
        for slot in range(t, t + d):
            j = slot % PERIODS
            coverage[j, list(group)] += 1
            for store in group:
                load += training[:, j * 6:(j + 1) * 6, store].sum(axis=1)
        total += distance(group) * (1 + 1.5 * np.maximum(0, np.ceil(load / CAPACITY) - 1))
    assert np.all(coverage == 1)
    np.testing.assert_allclose(replay(routes, training)[1], total)
    for z in BUFFERS:
        assert total.mean() <= replay(plan(stats, z), training)[1].mean() + 1e-8


@pytest.mark.parametrize("problem", [1, 2, 3])
def test_frozen_policy_transfer(problem):
    training = weeks(10, 52)
    stats = forecasts(training)
    history = weeks(100 + problem, 3000, problem=problem)
    baseline = replay(plan(stats, 0.5), history)[1]
    candidate = replay(plan(stats, 0, scenarios=training), history)[1]
    delta = candidate - baseline
    assert delta.mean() + 1.96 * delta.std(ddof=1) / np.sqrt(len(delta)) < 0


def test_table_two_cost_reconstruction_excludes_solution_e():
    from tutorial.albert_heijn_paper import COST, KM, MINUTES, fit_rates, historical_cost

    training = COST.copy()
    training[:, 4] = np.nan
    rates = fit_rates(training)
    np.testing.assert_allclose(rates, [0.60, 50.0], rtol=0, atol=0.00001)
    predicted = historical_cost(KM[:, 4], MINUTES[:, 4], rates)
    np.testing.assert_allclose(predicted, COST[:, 4], rtol=0, atol=0.10)
    # Distances and costs are printed to tenths, durations to whole minutes.
    tolerance = 0.05 + 0.60 * 0.05 + 50 * 0.5 / 60
    assert np.max(abs(historical_cost(KM, MINUTES, [0.60, 50]) - COST)) < tolerance
