"""Test the physical transition separately from the quality of any policy."""
import numpy as np
import pytest

import cimba as cb
from tutorial.renault.data import (
    CAP, DAILY_HOURS, EXCESS, HOURS, INITIAL, KM, LIMIT, N, RELEASE, SHARE, SHORT, T, request,
)
from tutorial.renault.model import Network, WINDOW, draw, released
from tutorial.renault.transition import book, morning, receive, step, storage


def test_release_consumption_two_stop_arrival_and_conservation():
    # The second leg brings the cumulative journey to exactly the driving limit.
    i, j = 19, 27
    assert HOURS[N, i] < DAILY_HOURS == HOURS[N, i] + HOURS[i, j]
    stock = INITIAL.copy()
    pipeline = np.zeros(T * N, dtype=int)
    history = np.zeros_like(pipeline)
    shocks = np.zeros(N)
    history[:N] = draw(0, shocks)
    wanted, missing, penalty = morning(stock, int(RELEASE[0] * 0.75), history[:N])
    available = int(RELEASE[0] * 0.75)
    assert stock[N] == available
    assert missing == wanted > 0  # all suppliers open empty
    assert penalty == SHORT @ history[:N]
    assert not history[N:].any()

    freight, stops = book(0, stock, pipeline, np.array([[i, 7, j, 9, -1, 0], [i, 1, -1, 0, -1, 0]]))
    assert stops == 3
    assert freight == 2 * (150 + KM[N, i]) + 3 * 40 + KM[i, j]
    assert stock[N] == available - 17
    assert stock[i] == stock[j] == 0  # neither load can serve today's requests
    assert pipeline[i] == 8 and pipeline[N + j] == 9
    receive(0, stock, pipeline)
    assert stock[i] == 8 and stock[j] == 0
    assert stock.sum() + pipeline.sum() == available
    history[N:2 * N] = draw(1, shocks)
    wanted, missing, _ = morning(stock, int(RELEASE[1] * 0.75), history[N:2 * N])
    assert stock[j] == 0
    assert wanted - missing == min(8, history[N + i])
    receive(1, stock, pipeline)
    assert stock[j] == 9 and not pipeline.any()
    assert stock.sum() == available + int(RELEASE[1] * 0.75) - (wanted - missing)


@pytest.mark.parametrize("bad", [[*row, -1, 0] for row in [
    [0, CAP + 1, -1, 0], [1, CAP, 2, 1], [1, 2, 1, 1], [N, 1, -1, 0],
    [1, 1, N, 2], [-1, 1, -1, 0], [1, -1, -1, 0], [0, 0, 1, 1],
    [2, 1, -1, 1], [2, 1, 0, 0], [2, 1, 0, -1], [19, 1, 27, 1],
]] + [
    [1, 1, 2, 1, 1, 1],           # third stop repeats the first
    [1, 1, 2, 1, 2, 1],           # third stop repeats the second
    [1, 1, -1, 0, 2, 1],          # a third stop after an empty second
    [1, 1, 2, 1, 3, CAP - 1],     # three loads exceed one truck
    [1, 1, 2, 1, 3, 0],           # an empty third drop
    [19, 1, 27, 1, 3, 1],         # third arrival falls after the horizon
])
def test_bad_second_route_rejects_whole_manifest(bad):
    stock = INITIAL.copy()
    stock[N] = 2 * CAP
    pipeline = np.zeros(T * N, dtype=int)
    freight, _ = book(T - 1, stock, pipeline, np.array([[0, 2, -1, 0, -1, 0], bad]))
    assert np.isinf(freight)
    assert stock[N] == 2 * CAP and not pipeline.any()


def test_three_stop_route_costs_and_arrivals():
    i, j, k = 2, 4, 9
    assert HOURS[N, i] + HOURS[i, j] + HOURS[j, k] < DAILY_HOURS
    stock = INITIAL.copy()
    stock[N] = 30
    pipeline = np.zeros(T * N, dtype=int)
    freight, stops = book(0, stock, pipeline, np.array([[i, 5, j, 6, k, 7]]))
    assert stops == 3
    assert freight == 150 + 3 * 40 + KM[N, i] + KM[i, j] + KM[j, k]
    assert stock[N] == 12 and pipeline[i] == 5 and pipeline[j] == 6 and pipeline[k] == 7


def test_depot_cannot_be_overdrawn_across_vehicles():
    stock = INITIAL.copy()
    stock[N] = CAP
    pipeline = np.zeros(T * N, dtype=int)
    freight, _ = book(0, stock, pipeline, np.array([[0, CAP, -1, 0, -1, 0], [1, 1, -1, 0, -1, 0]]))
    assert np.isinf(freight)
    assert stock[N] == CAP and not pipeline.any()


def test_nightly_threshold_is_soft_and_applies_after_receipts():
    stock = LIMIT[0].copy()
    assert storage(0, stock) == (0, 0)
    stock[N] += 3
    pipeline = np.zeros(T * N, dtype=int)
    pipeline[2] = 5
    receive(0, stock, pipeline)
    assert storage(0, stock) == (3 * EXCESS[N], 5 * EXCESS[2])


def run_trace(shocks):
    model = Network()
    model.mode = cb.sweep(0, 1, 2, 3)
    model.buffer = 0.75
    model.shock = cb.inputs.trace(shocks)
    model.manifest.capture()
    model.shipped.capture()
    model.closing.capture()
    return cb.Experiment(model, window=WINDOW).run(workers=1, on_failure="raise")[model]


def test_native_timing_and_information_boundary():
    shocks = np.zeros(T * N)
    results = run_trace(shocks)
    assert np.isfinite(results.total.values).all()
    np.testing.assert_array_equal(results.total.values, results.transport.values
                                  + results.shortage.values + results.depot_excess.values
                                  + results.supplier_excess.values)
    requests = np.array([[request(day, i, 0.) for i in range(N)] for day in range(T)])
    released = np.floor(SHARE * RELEASE).astype(int)  # default regional share
    assert np.all(results.requested.values == requests.sum())
    assert np.all(results.opening_short.values == requests[0].sum())
    for mode in range(4):
        _, closing = results.closing.trial(mode, 0)
        assert len(closing) == T
        assert closing[-1] == (INITIAL.sum() + released.sum() - requests.sum()
                               + results.substitutes.values[mode, 0])
        # Independently reconstruct every evening's stock from the manifest.
        deliveries = np.zeros_like(requests)
        for day, *stops in results.manifest.trial(mode, 0)[1].reshape(-1, 7).astype(int):
            here, hours = N, 0
            for site, units in zip(stops[::2], stops[1::2]):
                if site < 0:
                    break
                hours += HOURS[here, site]
                deliveries[day + hours // DAILY_HOURS, site] += units
                here = site
        on_hand = INITIAL[:N].copy()
        served = np.zeros(T, dtype=int)
        for day in range(T):
            used = np.minimum(on_hand, requests[day])
            served[day] = used.sum()
            on_hand += deliveries[day] - used
        np.testing.assert_array_equal(closing, INITIAL.sum() + np.cumsum(released - served))

    # At every possible cut, change all later draws. No earlier dispatch may change.
    for cut in range(1, T):
        changed = shocks.copy()
        changed[cut * N:] = 3.0
        other = run_trace(changed)
        for mode in range(4):
            before = results.manifest.trial(mode, 0)[1].reshape(-1, 7)
            after = other.manifest.trial(mode, 0)[1].reshape(-1, 7)
            np.testing.assert_array_equal(before[before[:, 0] < cut], after[after[:, 0] < cut])
            for original, altered in ((results.shipped, other.shipped),
                                      (results.closing, other.closing)):
                np.testing.assert_array_equal(original.trial(mode, 0)[1][:cut],
                                              altered.trial(mode, 0)[1][:cut])


@pytest.mark.parametrize("mode", [0, 3, 4])
def test_simulator_is_the_transition_function_composed_over_the_calendar(mode):
    """Replaying the recorded manifests through ``step`` alone reproduces the run."""
    shocks = np.random.default_rng(mode).standard_normal(T * N)
    model = Network()
    model.mode, model.buffer, model.horizon, model.priority = mode, 3., 6, 150.
    model.shock = cb.inputs.trace(shocks)
    model.manifest.capture()
    model.closing.capture()
    out = cb.Experiment(model, window=WINDOW).run(workers=1, on_failure="raise")[model]
    rows = out.manifest.trial(0, 0)[1].reshape(-1, 7).astype(np.int64)

    stock = INITIAL.copy()
    pipeline = np.zeros(T * N, dtype=np.int64)
    _, _, cost = morning(stock, released(0, SHARE), draw(0, shocks[:N]))
    for day in range(T):
        routes = rows[rows[:, 0] == day, 1:].copy()
        if day + 1 < T:
            cost += step(day, stock, pipeline, routes, released(day + 1, SHARE),
                         draw(day + 1, shocks[(day + 1) * N:(day + 2) * N]))
        else:  # the last night has no following morning
            freight, _ = book(day, stock, pipeline, routes)
            receive(day, stock, pipeline)
            cost += freight + sum(storage(day, stock))
    assert cost == pytest.approx(out.total.values.item())
    assert stock.sum() + pipeline.sum() == out.closing.trial(0, 0)[1][-1]


def test_planner_draws_never_touch_the_request_stream():
    model = Network()
    model.mode = cb.sweep(3, 5, 5)
    model.futures = cb.sweep(1, 10, 30)
    model.buffer, model.horizon = 3., 6
    out = cb.Experiment(model, window=WINDOW, seed=7, replications=3,
                        seeding="common").run(on_failure="raise")[model]
    for r in range(3):
        np.testing.assert_array_equal(out.shock.prefix(0, r), out.shock.prefix(1, r))
        np.testing.assert_array_equal(out.shock.prefix(0, r), out.shock.prefix(2, r))
    assert (out.requested.values == out.requested.values[0]).all()


def test_trucks_unload_at_their_own_times_between_use_and_close():
    from tutorial.renault.model import CLOSE, DEPART, USE
    model = Network()
    model.mode, model.buffer, model.horizon, model.priority = 4, 3., 10, 150.
    model.manifest.capture()
    model.unloads.capture()
    out = cb.Experiment(model, window=WINDOW, seed=11).run(workers=1, on_failure="raise")[model]
    rows = out.manifest.trial(0, 0)[1].reshape(-1, 7).astype(int)
    drops = out.unloads.trial(0, 0)[1].reshape(-1, 3)
    expected = []
    for day, *stops in rows:
        here, hours = N, 0
        for site, units in zip(stops[::2], stops[1::2]):
            if site < 0:
                break
            hours += HOURS[here, site]
            expected.append((day + hours // DAILY_HOURS, site, units))
            here = site
    assert len(drops) == len(expected) > 0
    assert sorted(map(tuple, drops[:, 1:].astype(int).tolist())) == sorted(
        (int(s), int(u)) for _, s, u in expected)
    when, day = drops[:, 0], np.floor(drops[:, 0])
    assert np.all(when - day >= DEPART) and np.all(when - day < DEPART + DAILY_HOURS / 24)
    assert USE < DEPART and DEPART + DAILY_HOURS / 24 <= CLOSE
    assert sorted(zip(day.astype(int).tolist(), drops[:, 1].astype(int).tolist())) == sorted(
        (int(d), int(s)) for d, s, _ in expected)
    assert np.all(np.diff(when) >= 0)  # the event queue releases them in time order
