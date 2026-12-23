from itertools import product

import numpy as np
import pytest

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import inventory_benchmark as inv  # noqa: E402


def replay(policy, errors, delays):
    shop = inv.Store()
    shop.weeks = len(errors)
    shop.policy = policy
    shop.error = cb.inputs.trace(errors)
    shop.delay = cb.inputs.trace(delays)
    shop.orders.capture()
    result = cb.Experiment(shop, seed=7).run(on_failure="raise")[shop]
    return result, result.orders.trial(0, 0)[1]


def test_lost_sales_and_two_orders_arriving_together():
    # Demand is 72, 24, 26. The first 40 units arrive late, with the next 60.
    result, orders = replay(inv.MinMax(3.0, 4.0), [20 / 3, 0.0, 0.0], [0.1, 0.9, 0.2])
    np.testing.assert_array_equal(orders, [4, 6, 0])
    assert result.cost.values[0, 0] == 2 * 60 + (12 + 24) * 9 + 74
    assert result.order_count.values[0, 0] == 2
    assert result.mean_stock.values[0, 0] == pytest.approx(74 / 3)
    assert result.fill.values[0, 0] == pytest.approx(1 - 36 / 122)


def cheapest_order(week, stock, due, buffer):
    """Enumerate all 729 plans independently of the Pyomo formulation."""
    forecast = np.take(inv.FORECAST, range(week, week + inv.HORIZON + 1), mode="wrap")

    def price(cases):
        available = max(0, stock - forecast[0]) + due - buffer
        cost = 0
        for quantity, wanted in zip(cases, forecast[1:]):
            balance = available + inv.PACK * quantity - wanted
            available = max(0, balance)
            cost += (inv.ORDER * (quantity > 0) + inv.HOLD * available
                     + inv.LOST * max(0, -balance))
        return cost, cases[0]

    plans = product(range(inv.MAX_CASES + 1), repeat=inv.HORIZON)
    return min(plans, key=price)[0]


@pytest.mark.parametrize("buffer", [0, 30])
def test_rolling_orders_match_exhaustive_search(buffer):
    # Cross a season boundary and mix one- and two-week receipts.
    delays = [0.1, 0.9] * 7
    errors = [0.0] * len(delays)
    _, orders = replay(inv.Rolling(buffer), errors, delays)
    stock, due = 60, 0
    for week, delay in enumerate(delays):
        cases = cheapest_order(week, stock, due, buffer)
        assert orders[week] == cases
        stock = max(0, stock - inv.FORECAST[week % len(inv.FORECAST)]) + due
        due = 0
        if delay < inv.LATE:
            due = inv.PACK * cases
        else:
            stock += inv.PACK * cases


def test_lookahead_cannot_see_this_weeks_surprises():
    rule = inv.Lookahead(2.5, 4.5)
    _, first = replay(rule, [-1.0], [0.1])
    _, second = replay(rule, [1.0], [0.9])
    np.testing.assert_array_equal(first, second)


def test_rollout_matches_the_store_when_it_follows_the_same_rule():
    errors = [0.0, -0.5, 1.0, -1.0, 0.3, 0.0]
    delays = [0.1, 0.8, 0.7, 0.2, 0.1, 0.9]
    actual, orders = replay(inv.MinMax(3.0, 4.0), errors, delays)
    wanted = np.array([inv.demand(t, e) for t, e in enumerate(errors)])
    late = np.array(delays) < inv.LATE
    predicted = inv.rollout(0, 60, 0, int(orders[0]), wanted, late, 3.0, 4.0)
    assert predicted == actual.cost.values[0, 0]


def test_tuned_policies_share_actual_paths_and_pair_by_year():
    rule, plan, test = inv.benchmark(training=2, testing=3, workers=2)
    assert rule.minimum < rule.maximum
    assert plan.buffer in range(0, 51, 10)
    assert test.cost.shape == (4, 3)
    for source in (test.error, test.delay):
        for year in range(3):
            expected = source.rows(0, year)
            assert len(expected) == 52
            for policy in range(1, 4):
                np.testing.assert_array_equal(source.rows(policy, year), expected)
    for policy in range(1, 4):
        delta = test.cost.compare(a=0, b=policy)
        assert delta.count == 3
        assert delta.difference == pytest.approx(
            (test.cost.values[policy] - test.cost.values[0]).mean())
