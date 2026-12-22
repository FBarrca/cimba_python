"""Chapters 23 to 25: stress the bottling policies, then choose one and plan a trial.

The plant or its data change, and nobody tells the policies.
Run with ``python -m tutorial.bottling_stress``. It takes about four minutes.
Add ``--bad-quarters`` to look at the worst 10% of quarters instead, or
``--pilot`` to plan a trial in the real plant.
"""

import sys
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import LinearRegression

import cimba as cb
from cimba import inputs

from tutorial.bottling import CHANGEOVER, DRINKS, REPAIR, WINDOW
from tutorial.bottling_forecast import fit, forecasting_plant, promotion_weeks
from tutorial.bottling_lookahead import N, SAFETY_STOCK, buffered_planner, planner, rule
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
    """The demand and calendar of chapter 19, with this drink's changes."""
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
    return {"Rule": rule("No forecast"), "Safety": buffered_planner(**SAFETY_STOCK),
            "Planner": planner(100), "Network": learned(network),
            "Guarded": guarded(network)}


def tail_costs(costs, worst=0.10):
    """One value per quarter. Their mean is the CVaR: the mean of the worst quarters."""
    limit = np.quantile(costs, 1 - worst, axis=-1, keepdims=True)
    return limit + np.maximum(0, costs - limit) / worst


def cvar(costs):
    return tail_costs(costs).mean(axis=-1)


def tune_for_tail(models, weights, replications=2000, *, seed=101, workers=None):
    """The rule's best start and target for mean cost + weight * CVaR."""
    policy = rule("No forecast")
    starts, targets = np.arange(5.0, 13.0).tolist(), np.arange(10.0, 20.0).tolist()
    policy.start, policy.target = cb.sweep(*starts), cb.sweep(*targets)
    plant, results = simulate(policy, Condition(), models, replications,
                              seed=seed, workers=workers)
    costs = results[plant].cost.values          # one row per pair, target changes fastest
    best = {}
    for weight in weights:
        objective = costs + weight * tail_costs(costs)
        i, j = divmod(int(objective.mean(axis=-1).argmin()), len(targets))
        best[weight] = starts[i], targets[j]
    return best


def bad_quarters(replications=10_000):
    """Compare the worst 10% of quarters."""
    models, policies = fit(), candidates()
    # The planner would need more than ten minutes for this many quarters.
    runs = [(name, policies[name], Condition()) for name in ("Rule", "Safety", "Guarded")]
    for weight, (start, target) in tune_for_tail(models, (0, 1, 4)).items():
        tuned = rule("No forecast")
        tuned.start, tuned.target = start, target
        runs.append((f"Rule {start:g}/{target:g}, weight {weight}", tuned, Condition()))
    fast = Condition(line=changeovers(0.5))
    runs += [(f"{name}, fast changes", policies[name], fast) for name in ("Rule", "Guarded")]

    print(f"{'Cost per week':<24}{'Mean':>8}{'CVaR':>8}{'CVaR vs rule, 95% CI':>27}")
    costs = {}
    for name, policy, condition in runs:
        plant, results = simulate(policy, condition, models, replications, seed=37)
        costs[name] = results[plant].cost.values[0]
        if name == "Rule":
            lost = results[plant].lost.values[0]
        change, lower, upper = interval(tail_costs(costs["Rule"]), tail_costs(costs[name]))
        comparison = "" if name == "Rule" else (
            f"{change:>+8,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>19}")
        print(f"{name:<24}{costs[name].mean():>8,.0f}{cvar(costs[name]):>8,.0f}{comparison}",
              flush=True)
    bad = {name: values >= np.quantile(values, 0.9) for name, values in costs.items()}
    print(f"\nPallets lost a week with the rule: {lost[bad['Rule']].mean():.0f} in the worst "
          f"quarters, {lost[~bad['Rule']].mean():.0f} in the others")
    for name in ("Safety", "Guarded"):
        shared = (bad["Rule"] & bad[name]).sum() / bad["Rule"].sum()
        print(f"The rule's worst quarters that are also among the worst for {name}: {shared:.0%}")


def pilot_costs(replications=4000):
    """Weekly costs of the rule and the guarded network in the same quarters."""
    models, policies = fit(), candidates()
    costs = []
    for name in ("Rule", "Guarded"):
        plant, results = simulate(policies[name], Condition(), models, replications, seed=43)
        costs.append(results[plant].cost.values[0])
    return costs


def pilot(replications=4000):
    """How easily would a trial show that the guarded network is cheaper than the rule?"""
    old, new = pilot_costs(replications)
    saving = old - new
    other_quarters = np.random.default_rng(0).permutation(new)
    # Quarters needed for a clear answer (5% level) in 80% of trials.
    factor = (1.96 + 0.84)**2 / saving.mean()**2
    print(f"{'Compare':<24}{'New policy looks better':>24}{'Quarters needed':>17}")
    print(f"{'The same quarters':<24}{(new < old).mean():>24.0%}{factor * saving.var():>17.0f}")
    print(f"{'Different quarters':<24}{(other_quarters < old).mean():>24.0%}"
          f"{factor * (old.var() + new.var()):>17.0f} each")


def main(replications=200):
    models, policies = fit(), candidates()
    print(f"{'Cost per week':<22}" + "".join(f"{name:>8}" for name in policies)
          + f"{'Guarded vs rule, 95% CI':>25}")
    expected = {}
    for title, condition in CONDITIONS.items():
        costs = []
        for name, policy in policies.items():
            plant, results = simulate(policy, condition, models, replications)
            costs.append(results[plant].cost.values[0])
            if title == "As expected":
                expected[name] = plant, results
        change, lower, upper = interval(costs[0], costs[-1])
        print(f"{title:<22}" + "".join(f"{cost.mean():>8,.0f}" for cost in costs)
              + f"{change:>+8,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>17}", flush=True)

    print(f"\n{'Demand lost, %':<22}" + "".join(f"{drink:>8}" for drink in DRINKS))
    for name, (plant, results) in expected.items():
        print(f"{name:<22}" + "".join(
            f"{100 * results[drink].lost_share.mean()[0]:>8.1f}" for drink in plant.drinks))

    print(f"\n{'Other prices':<22}" + "".join(f"{name:>8}" for name in policies))
    for title, lost_sale, changeover in (("Lost sale €40", 40, 800), ("Lost sale €300", 300, 800),
                                         ("Changeover €200", 120, 200),
                                         ("Changeover €2,000", 120, 2000)):
        print(f"{title:<22}" + "".join(f"{score(results[plant], lost_sale, changeover):>8,.0f}"
                                       for plant, results in expected.values()))


if __name__ == "__main__":
    if "--bad-quarters" in sys.argv[1:]:
        bad_quarters()
    elif "--pilot" in sys.argv[1:]:
        pilot()
    else:
        main()
