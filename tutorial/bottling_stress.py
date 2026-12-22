"""Chapter 14: stress the bottling policies, then choose one.

The plant or its data change, and nobody tells the policies.
Run with ``python -m tutorial.bottling_stress``. It takes about four minutes.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LinearRegression

import cimba as cb
from cimba import inputs

from tutorial.bottling import CHANGEOVER, DRINKS, REPAIR, WINDOW
from tutorial.bottling_forecast import fit, forecasting_plant, promotion_weeks
from tutorial.bottling_lookahead import N, planner, rule
from tutorial.bottling_value import LearnedValue, learn, learned


@dataclass(frozen=True)
class Condition:
    """What is different from the plant that the policies were made for."""

    demand: tuple[float, ...] = (1.0,) * N      # per drink, 1 is as expected
    calendar_shift: int = 0                     # weeks the calendar is wrong by
    stuck: float | None = None                  # a forecast that never changes
    line: Mapping[str, object] = field(default_factory=dict)


def changeovers(times):
    return {"changeover": inputs.dist.gamma(shape=4, scale=times * CHANGEOVER / 4)}


CONDITIONS = {
    "As expected": Condition(),
    "Demand 20% higher": Condition(demand=(1.2,) * N),
    "Demand halved": Condition(demand=(0.5,) * N),
    "Cola down, Tonic up": Condition(demand=(0.5, 1.0, 1.0, 3.0, 1.0)),
    "Repairs twice as long": Condition(
        line={"repair": inputs.dist.exponential(mean=2 * REPAIR)}),
    "Changeovers x2": Condition(line=changeovers(2)),
    "Changeovers x3": Condition(line=changeovers(3)),
    "Calendar 2 weeks off": Condition(calendar_shift=2),
    "Forecast stuck low": Condition(stuck=0.2),
    "Forecast stuck high": Condition(stuck=3.0),
}


def stressed_weeks(level, shift):
    """The demand and calendar of chapter 10, with this drink's changes."""
    def draw(rng, n):
        trend, promo = promotion_weeks(rng, n).T
        return np.column_stack((level * trend, np.roll(promo, shift)))
    return draw


def stuck_forecast(level):
    return LinearRegression().fit(np.zeros((9, 4)), np.full(9, level))


def simulate(policy, condition, models, replications=200, *, seed=31, workers=None):
    """Run a policy that doesn't know about the condition."""
    if condition.stuck is not None:
        models = [stuck_forecast(condition.stuck)] * N
    plant = forecasting_plant(policy, models)
    for drink, level in zip(plant.drinks, condition.demand):
        weeks = inputs.generated(stressed_weeks(level, condition.calendar_shift),
                                 columns=("trend", "promo"), length=20)
        drink.trend, drink.promo = weeks["trend"], weeks["promo"]
    for name, source in condition.line.items():
        setattr(plant, name, source)
    results = cb.Experiment(plant, replications=replications, window=WINDOW, seed=seed).run(
        workers=workers, on_failure="raise")
    return plant, results


class GuardedValue(LearnedValue):
    """Assume mean demand for a drink when its forecast isn't plausible."""

    lowest: cb.Param[float] = 0.4
    highest: cb.Param[float] = 2.5

    @cb.function
    def score_options(self) -> None:
        for i in range(N):
            drink = self.plant.drinks[i]
            plausible = self.lowest < drink.outlook < self.highest
            self.state[i] = drink.cover()
            self.state[N + i] = drink.outlook if plausible else 1.0
            self.state[2 * N + i] = 1.0 if i == self.plant.setup else 0.0
        self.value.predict_into(self.score, self.state)


def guarded(model):
    policy = GuardedValue()
    policy.value = inputs.sklearn(model)
    return policy


def interval(before, after):
    change = cb.Samples(np.stack((before, after))).compare(a=0, b=1)
    lower, upper = change.confidence_interval(0.95)
    return change.difference, lower, upper


def score(days, lost_sale, changeover):
    """Mean weekly cost of finished simulations under other prices."""
    return (7 * days.stock.values[0] + lost_sale * days.lost.values[0]
            + changeover * days.changeovers.values[0]).mean()


def candidates():
    *_, (_, network) = learn()
    return {"Rule": rule("No forecast"), "Planner": planner(100),
            "Network": learned(network), "Guarded": guarded(network)}


def main(replications=200):
    models, policies = fit(), candidates()
    print(f"{'Cost per week':<22}" + "".join(f"{name:>9}" for name in policies)
          + f"{'Guarded vs rule, 95% CI':>28}")
    expected = {}
    for title, condition in CONDITIONS.items():
        costs = []
        for name, policy in policies.items():
            plant, results = simulate(policy, condition, models, replications)
            costs.append(results[plant].cost.values[0])
            if title == "As expected":
                expected[name] = plant, results
        change, lower, upper = interval(costs[0], costs[-1])
        print(f"{title:<22}" + "".join(f"{cost.mean():>9,.0f}" for cost in costs)
              + f"{change:>+9,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>19}", flush=True)

    print(f"\n{'Demand lost, %':<22}" + "".join(f"{drink:>9}" for drink in DRINKS))
    for name, (plant, results) in expected.items():
        print(f"{name:<22}" + "".join(
            f"{100 * results[drink].lost_share.mean()[0]:>9.1f}" for drink in plant.drinks))

    print(f"\n{'Other prices':<22}" + "".join(f"{name:>9}" for name in policies))
    for title, lost_sale, changeover in (("Lost sale €40", 40, 800), ("Lost sale €300", 300, 800),
                                         ("Changeover €200", 120, 200),
                                         ("Changeover €2,000", 120, 2000)):
        print(f"{title:<22}" + "".join(f"{score(results[plant], lost_sale, changeover):>9,.0f}"
                                       for plant, results in expected.values()))


if __name__ == "__main__":
    main()
