from itertools import product

import numpy as np
import pytest

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import inventory_benchmark as inv  # noqa: E402


def replay(policy, errors, delays, price=inv.LOST):
    shop = inv.Store()
    shop.weeks = len(errors)
    shop.price = price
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


def cheapest_order(week, stock, due, buffer, penalty):
    """Enumerate all 729 plans independently of the Pyomo formulation."""
    forecast = np.take(inv.FORECAST, range(week, week + inv.HORIZON + 1), mode="wrap")

    def price(cases):
        available = max(0, stock - forecast[0]) + due - buffer
        cost = 0
        for quantity, wanted in zip(cases, forecast[1:]):
            balance = available + inv.PACK * quantity - wanted
            available = max(0, balance)
            cost += (inv.ORDER * (quantity > 0) + inv.HOLD * available
                     + penalty * max(0, -balance))
        return cost, cases[0]

    plans = product(range(inv.MAX_CASES + 1), repeat=inv.HORIZON)
    return min(plans, key=price)[0]


@pytest.mark.parametrize("buffer, price", [(0, 9), (30, 9), (10, 3), (30, 36)])
def test_rolling_orders_match_exhaustive_search(buffer, price):
    # Cross a season boundary and mix one- and two-week receipts.
    delays = [0.1, 0.9] * 7
    errors = [0.0] * len(delays)
    _, orders = replay(inv.Rolling(buffer), errors, delays, price)
    stock, due = 60, 0
    for week, delay in enumerate(delays):
        cases = cheapest_order(week, stock, due, buffer, price)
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


@pytest.mark.parametrize("price", [3, 9, 36])
def test_rollout_matches_the_store_when_it_follows_the_same_rule(price):
    errors = [20 / 3, -0.5, 1.0, -1.0, 0.3, 0.0]
    delays = [0.1, 0.8, 0.7, 0.2, 0.1, 0.9]
    actual, orders = replay(inv.MinMax(3.0, 4.0), errors, delays, price)
    wanted = np.array([inv.demand(t, e) for t, e in enumerate(errors)])
    late = np.array(delays) < inv.LATE
    predicted = inv.rollout(0, 60, 0, int(orders[0]), wanted, late, 3.0, 4.0, price)
    assert predicted == actual.cost.values[0, 0]


@pytest.mark.parametrize("price, optimum", [(1, 24), (9, 66)])
def test_hindsight_inherits_the_stores_price(price, optimum):
    # Demand of 60 then 24. Lose 24 sales, or order three cases and hold six units.
    actual, _ = replay(inv.Policy(), [5.0, 0.0], [0.9, 0.9], price)
    assert actual.cost.values[0, 0] == 24 * price
    bounds, regret = inv.hindsight_and_regret(actual)
    assert bounds[0] == optimum
    assert regret.values[0, 0] == 24 * price - optimum


def schedule_cost(orders, wanted, late):
    """Price a schedule independently by booking deliveries on their arrival dates."""
    deliveries = [0] * (len(wanted) + 2)
    stock, cost = inv.INITIAL_STOCK, 0
    for week, cases in enumerate(orders):
        deliveries[week + 1 + int(late[week])] += inv.PACK * cases
        stock += deliveries[week]
        sold = min(stock, wanted[week])
        stock -= sold
        cost += inv.HOLD * stock + inv.LOST * (wanted[week] - sold) + inv.ORDER * (cases > 0)
    return cost


@pytest.mark.parametrize("wanted, late", [
    ([60, 80], [False, False]),                  # the first order can serve week two
    ([60, 80], [True, False]),                   # no order can arrive in time
    ([60, 0, 160], [True, False, False]),        # two full shipments arrive together
    ([75, 7, 51, 23], [False, True, True, False]),
    ([0, 0, 0, 0], [False, False, False, False]),
])
def test_hindsight_matches_exhaustive_search(wanted, late):
    cost, orders = inv.hindsight(np.array(wanted), np.array(late))
    schedules = product(range(inv.MAX_CASES + 1), repeat=len(wanted))
    assert cost == min(schedule_cost(plan, wanted, late) for plan in schedules)
    assert len(orders) == len(wanted)
    assert np.all((0 <= orders) & (orders <= inv.MAX_CASES))
    assert orders[-1] == 0
    assert schedule_cost(orders, wanted, late) == cost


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

    bounds, regret = inv.hindsight_and_regret(test)
    assert bounds.shape == (3,)
    assert np.all(regret.values >= 0)
    for year in range(3):
        errors = test.error.prefix(0, year)
        wanted = np.array([inv.demand(t, e) for t, e in enumerate(errors)])
        late = test.delay.prefix(0, year) < inv.LATE
        _, orders = inv.hindsight(wanted, late)
        assert bounds[year] == schedule_cost(orders, wanted, late)
        expected = test.cost.values[:, year] - bounds[year]
        np.testing.assert_array_equal(regret.values[:, year], expected)
    # Subtracting the same bound preserves every paired policy difference.
    np.testing.assert_array_equal(np.diff(regret.values, axis=0),
                                  np.diff(test.cost.values, axis=0))
