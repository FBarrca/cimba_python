import numpy as np
import pytest

import cimba as cb
from tutorial.bottling import (
    CHANGEOVER_COST, DEMAND, LOST_SALE, SCENARIOS, STORAGE, WINDOW, FixedSequence, Plant,
    Policy, bind, simulate, tune)
from tutorial.bottling_policies import MostUrgent, compare, service_levels

AVERAGE = SCENARIOS["Everything average"]


class OnlyCola(Policy):
    @cb.function
    def next_drink(self) -> int:
        return 0 if self.plant.drinks[0].cover() < 6.0 else -1


def test_an_idle_plant_loses_every_sale_after_the_stock_runs_out():
    plant = bind(Plant(Policy()), *AVERAGE)
    day = simulate(plant, 1)[plant]
    # Six days of stock are gone before the 28-day warmup ends.
    np.testing.assert_allclose(day.lost[0, 0], 7 * sum(DEMAND), rtol=0.01)
    assert day.stock[0, 0] == 0 and day.changeovers[0, 0] == 0


def test_making_one_drink_starves_the_others():
    plant = bind(Plant(OnlyCola()), *AVERAGE)
    results = simulate(plant, 1)
    shares = [results[drink].lost_share[0, 0] for drink in plant.drinks]
    np.testing.assert_allclose(shares, [0, 1, 1, 1, 1], atol=0.03)
    assert results[plant].changeovers[0, 0] == 0


def test_cost_adds_storage_lost_sales_and_changeovers():
    plant = bind(Plant(FixedSequence()))
    out = simulate(plant, 20)[plant]
    np.testing.assert_allclose(
        out.cost.values, 7 * STORAGE * out.stock.values + LOST_SALE * out.lost.values
        + CHANGEOVER_COST * out.changeovers.values)


def test_the_fixed_sequence_keeps_its_order_and_the_urgent_rule_does_not():
    def runs(policy):
        plant = bind(Plant(policy))
        for drink in plant.drinks:
            drink.stock = cb.FractionalContainer()
            drink.stock.capture()
        results = cb.Experiment(plant, replications=1, window=WINDOW, seed=5).run(
            on_failure="raise")
        made = []
        for i, drink in enumerate(plant.drinks):
            times, level = results[drink].stock.trial(0, 0)
            made.extend((t, i) for t in times[1:][np.diff(level) > 0])
        order = [i for _, i in sorted(made)]
        return [a for a, b in zip(order, order[1:]) if a != b]

    fixed = runs(FixedSequence())
    assert len(fixed) > 10
    assert all((b - a) % 5 == 1 for a, b in zip(fixed, fixed[1:]))
    urgent = runs(MostUrgent())
    assert any((b - a) % 5 != 1 for a, b in zip(urgent, urgent[1:]))


def test_the_plan_tuned_on_averages_breaks_when_the_plant_varies():
    plan = FixedSequence()
    tune(plan, "Everything average", replications=1)
    assert (plan.start, plan.target) == (2.5, 8.5)
    costs = []
    for line, orders in SCENARIOS.values():
        plant = bind(Plant(plan), line, orders)
        costs.append(simulate(plant, 300)[plant].cost.mean()[0])
    assert costs == sorted(costs)
    assert costs[-1] > 2.5 * costs[0]


@pytest.mark.parametrize("settings", [(2.5, 8.5), (6.0, 10.0)])
def test_reacting_to_stock_is_cheaper_with_the_same_settings(settings):
    policies = FixedSequence(), MostUrgent()
    for policy in policies:
        policy.start, policy.target = settings
    plant, results = compare(*policies, replications=300)
    drink = results[plant.drinks[0]]
    np.testing.assert_array_equal(drink.trend.prefix(0, 3), drink.trend.prefix(1, 3))
    assert results[plant].cost.compare(a=0, b=1).confidence_interval(0.95)[1] < 0


def test_the_best_service_level_follows_from_the_price_of_a_lost_sale():
    prices, service, best, forced = zip(*service_levels(target=0.97, replications=100))
    assert prices == (40, 120, 300)
    assert service[0] < service[1] < service[2]
    extra = np.array(forced) / best - 1
    assert (extra >= 0).all() and extra[0] > 0.1 and extra[0] > extra[1] >= extra[2]
