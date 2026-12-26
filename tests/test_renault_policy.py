"""Small decisions with independently checkable marginal and rollout costs."""
import numpy as np

from tutorial.renault.data import INITIAL, N, PLAN, T, forecast, imagine
from tutorial.renault.policy import build, dispatch, realize, rollout, sampled


def test_a_buffer_can_make_a_direct_visit_economic():
    # 28 km to site 2, €218 trip. 13 avoided substitutes save only €208.
    stock = INITIAL.copy()
    stock[N] = 100
    demand = np.zeros_like(PLAN)
    demand[1, 2] = 13
    assert not len(build(0, stock, demand, 5, 0.))
    # A quarter of a mean day adds 120/21/4 units, rounded up to two.
    stock[:N] = 10
    stock[2] = 0
    np.testing.assert_array_equal(build(0, stock, demand, 5, .25), [[2, 15, -1, 0, -1, 0]])


def test_rollout_values_later_use_and_does_not_change_live_stock():
    stock = INITIAL.copy()
    stock[N] = 20
    expected = np.zeros_like(PLAN, dtype=float)
    expected[2, 2] = 20
    wait = np.empty((0, 6), dtype=int)
    send = np.array([[2, 20, -1, 0, -1, 0]])
    # Tomorrow's release is zero. Waiting triggers a €218 visit tomorrow.
    assert rollout(0, stock, expected, wait, 1, 0., 1.) == 0
    assert rollout(0, stock, expected, wait, 2, 0., 1.) == 218
    assert rollout(0, stock, expected, send, 2, 0., 1.) == 218
    assert stock[N] == stock.sum() == 20


def test_lookahead_replans_from_the_new_observation():
    stock = INITIAL.copy()
    stock[N] = 134
    due = np.zeros(T * N, dtype=int)
    history = np.zeros_like(due)
    history[:N] = PLAN[0]
    for day in (0, 1):
        history[day * N + 2] += 20
        predicted = forecast(day, history)
        orders = dispatch(day, stock, due, history, 3, 6., 6, 1.)
        alternatives = [np.empty((0, 6), dtype=int)]
        alternatives.extend(build(day, stock, predicted, k, 6.) for k in (1, 3, 5, 10))
        costs = [rollout(day, stock, predicted, a, 6, 6., 1.) for a in alternatives]
        np.testing.assert_array_equal(orders, alternatives[np.argmin(costs)])


def test_third_stop_is_appended_only_when_it_pays():
    stock = INITIAL.copy()
    stock[N] = 154
    demand = np.zeros_like(PLAN)
    demand[1, [2, 4, 9]] = 10
    (route,) = build(0, stock, demand, 5, 0.)
    assert sorted(route[::2]) == [2, 4, 9] and route[1::2].sum() == 30
    demand[1, 9] = 1  # one substitute saved cannot cover a stop
    (route,) = build(0, stock, demand, 5, 0.)
    assert route[4] == -1 and route[5] == 0


def test_imagined_futures_start_tomorrow_and_reduce_to_the_forecast():
    history = np.zeros(T * N, dtype=int)
    history[:N] = PLAN[0] + 2
    expected = forecast(0, history)
    quiet = imagine(0, expected, np.zeros((1, 3, N)), 0)
    np.testing.assert_array_equal(quiet, np.rint(expected))
    noisy = imagine(0, expected, np.full((1, 3, N), 3.0), 0)
    assert (noisy[1:4] >= quiet[1:4]).all() and (noisy[1:4] > quiet[1:4]).any()
    np.testing.assert_array_equal(noisy[:1], quiet[:1])   # today is already observed
    np.testing.assert_array_equal(noisy[4:], quiet[4:])   # beyond the noise horizon


def test_sampled_lookahead_picks_the_lowest_average_over_shared_futures():
    stock = INITIAL.copy()
    stock[N] = 134
    due = np.zeros(T * N, dtype=int)
    history = np.zeros_like(due)
    history[:N] = PLAN[0]
    noise = np.random.default_rng(5).standard_normal((4, 6, N))
    orders = sampled(0, stock, due, history, 3., 6, 1., noise)
    expected = forecast(0, history)
    options = [np.empty((0, 6), dtype=int)] + [build(0, stock, expected, k, 3.) for k in (1, 3, 5, 10)]
    futures = [imagine(0, expected, noise, k) for k in range(4)]
    means = [np.mean([realize(0, stock, expected, f, o, 6, 3., 1.) for f in futures]) for o in options]
    np.testing.assert_array_equal(orders, options[int(np.argmin(means))])
    # With no noise the sampled rule is the combined rule.
    np.testing.assert_array_equal(sampled(0, stock, due, history, 3., 6, 1., np.zeros((1, 6, N))),
                                  dispatch(0, stock, due, history, 3, 3., 6, 1.))
