"""Chapter 18: plan the bottling line several weeks ahead.

At the end of every run the policy imagines what each choice could lead to, in
one average future or in many random ones, and takes the cheapest.
Run with ``python -m tutorial.bottling_lookahead``. It takes about two minutes.
"""

import numpy as np
from numba import njit

import cimba as cb
from cimba import inputs

from tutorial.bottling import (
    CHANGEOVER, CHANGEOVER_COST, DEMAND, LINE_RATE, LOST_SALE, REPAIR, STORAGE, TANK, UPTIME,
    WINDOW, Plant, Policy)
from tutorial.bottling_forecast import DESIGNS, TrustForecast, fit, forecasting_plant

N = len(DEMAND)
SPEED = LINE_RATE / (1 + REPAIR / UPTIME)       # pallets a day, with average stops
SIZES = (0.6, 1.0, 1.4)                         # run lengths to try, 1 is the rule's own
OPTIONS = 1 + N * len(SIZES)                    # wait, or one of these runs
AHEAD = 4                                       # weeks of imagined demand
SPREAD, MEMORY = 0.35, 0.7                      # how far demand strays, and for how long


@njit
def tanks(stock, demand, target):
    """Tanks that bring a drink to ``target`` days of cover, at least one."""
    return max(1, int(np.ceil((target * demand - stock) / (TANK * (1 - demand / SPEED)))))


@njit
def pass_time(stock, demand, future, now, days, made, pallets, safety=0.0, low_stock=0.0):
    """Sell for a while, add what was made, and return storage and lost sales.

    Stock below ``safety`` days costs ``low_stock`` euros per missing pallet a day.
    """
    cost = 0.0
    week = int(now / 7)
    for i in range(N):
        have = stock[i] + (pallets if i == made else 0.0)
        wanted = demand[i] * future[N * week + i] * days
        stock[i] = max(0.0, have - wanted)
        if wanted > have:
            cost += LOST_SALE * (wanted - have)
            days_in_stock = days * have / wanted
        else:
            days_in_stock = days
        cost += STORAGE * (have + stock[i]) / 2 * days_in_stock
        cost += low_stock * days * max(0.0, safety * demand[i] - (have + stock[i]) / 2)
    return cost


@njit
def most_urgent(stock, demand, start):
    urgent = 0
    for i in range(N):
        if stock[i] / demand[i] < stock[urgent] / demand[urgent]:
            urgent = i
    return urgent if stock[urgent] < start * demand[urgent] else -1


@njit
def imagine(stock, demand, future, setup, drink, size, start, target, horizon,
            safety=0.0, low_stock=0.0):
    """Cost of making ``drink`` now and following ``MostUrgent`` until the horizon.

    ``future`` holds each week's demand level per drink. ``stock`` is overwritten.
    """
    now = cost = 0.0
    while now < horizon:
        if drink < 0:                                       # wait six hours
            left, step = 1, 0.25
        else:
            if drink != setup:
                cost += CHANGEOVER_COST
                cost += pass_time(stock, demand, future, now, CHANGEOVER, -1, 0.0,
                                  safety, low_stock)
                now += CHANGEOVER
                setup = drink
            left, step = tanks(stock[drink], demand[drink], size * target), TANK / SPEED
        while left > 0 and now < horizon:
            batch = min(left, 6)                            # about a day at a time
            cost += pass_time(stock, demand, future, now, batch * step, drink, batch * TANK,
                              safety, low_stock)
            now += batch * step
            left -= batch
        drink, size = most_urgent(stock, demand, start), 1.0
    return cost


@njit
def decode(option):
    """Option 0 waits. The others are each drink with each run length."""
    if option == 0:
        return -1, 1.0
    return (option - 1) // len(SIZES), SIZES[(option - 1) % len(SIZES)]


class RunPolicy(Policy):
    """Score every next run, start the cheapest and finish it."""

    target: cb.Param[float] = 9.5           # MostUrgent's setting, from chapter 15
    caution: cb.Param[float] = 0.0          # euros a change of drink must save
    score: cb.Array[float] = cb.Array(OPTIONS)
    tanks_left: int = 0
    next_plan: float = 0.0

    @cb.function
    def score_options(self) -> None:
        """Write the cost of each option into ``score``."""

    @cb.function
    def next_drink(self) -> int:
        plant = self.plant
        if plant.running and self.tanks_left > 0:           # finish the planned run
            self.tanks_left -= 1
            return plant.setup
        if not plant.running and cb.now() < self.next_plan:
            return -1
        self.next_plan = cb.now() + 0.25

        self.score_options()
        best = 0
        for option in range(OPTIONS):
            if option > 0 and decode(option)[0] != plant.setup:
                self.score[option] += self.caution
            if self.score[option] < self.score[best]:
                best = option
        drink, size = decode(best)
        if drink >= 0:
            self.tanks_left = tanks(plant.drinks[drink].stock.level(),
                                    plant.drinks[drink].demand, size * self.target) - 1
        return drink


class PlanAhead(RunPolicy):
    """Try every next run in the same imagined futures."""

    start: cb.Param[float] = 4.5            # MostUrgent's other setting
    horizon: cb.Param[float] = 21.0         # days
    futures: cb.Param[int] = 100
    spread: cb.Param[float] = SPREAD
    inflate: cb.Param[float] = 1.0          # plan for this many times the demand
    safety: cb.Param[float] = 0.0           # days of stock the plan tries to keep
    low_stock: cb.Param[float] = 0.0        # euros a day per pallet below that
    surprise: cb.Input[float]               # standard normal, for imagined demand only

    demand: cb.Array[float] = cb.Array(list(DEMAND))
    stock: cb.Array[float] = cb.Array(N)
    future: cb.Array[float] = cb.Array(N * (AHEAD + 1))

    @cb.function
    def score_options(self) -> None:
        for option in range(OPTIONS):
            self.score[option] = 0.0
        for _ in range(self.futures):
            self.draw_future()
            for option in range(OPTIONS):
                for i in range(N):
                    self.stock[i] = self.plant.drinks[i].stock.level()
                drink, size = decode(option)
                self.score[option] += imagine(
                    self.stock, self.demand, self.future, self.plant.setup, drink, size,
                    self.start, self.target, self.horizon,
                    self.safety, self.low_stock) / self.futures

    @cb.function
    def draw_future(self) -> None:
        """One possible demand level per drink and week, starting from the forecast."""
        for i in range(N):
            level = 0.0
            for week in range(AHEAD):
                expected = self.plant.drinks[i].outlook if week == 0 else 1.0
                if self.spread > 0:
                    memory = MEMORY if week > 0 else 0.0
                    level = memory * level + (1 - memory**2)**0.5 * self.surprise.next()
                    expected *= np.exp(self.spread * level - self.spread**2 / 2)
                self.future[N * week + i] = self.inflate * expected


def rule(name):
    """A tuned policy from chapter 16."""
    policy = TrustForecast()
    policy.start, policy.target, policy.trust_next, policy.trust_length = DESIGNS[name][2]
    return policy


def planner(futures=100, spread=SPREAD):
    policy = PlanAhead()
    policy.futures, policy.spread = futures, spread
    policy.surprise = inputs.dist.normal()
    return policy


def buffered_planner(**settings):
    """One average future, with a safety margin."""
    policy = planner(1, spread=0.0)
    for name, value in settings.items():
        setattr(policy, name, value)
    return policy


def tune_safety_stock(models, *, seed=1, replications=150, evaluations=400, workers=None):
    """Find the safety stock and the settings that go with it. Takes a few minutes."""
    policy = buffered_planner(
        safety=cb.decision(0.0, 12.0, step=0.5), low_stock=cb.decision(0.0, 30.0, step=1.0),
        start=cb.decision(2.0, 12.0, step=0.5), target=cb.decision(5.0, 18.0, step=0.5),
        caution=cb.decision(0.0, 1500.0, step=100.0))
    plant = forecasting_plant(policy, models)
    cb.Optimization(plant, minimize=lambda results: results[plant].cost,
                    replications=replications, window=WINDOW, seed=seed).run(
                        evaluations=evaluations, workers=workers).apply()
    return policy


# The best of three searches with ``tune_safety_stock``, compared on other quarters.
SAFETY_STOCK = dict(safety=7.5, low_stock=6.0, start=7.0, target=11.0, caution=700.0)


def flat_forecast():
    """Models that always predict mean demand."""
    models = fit()
    for model in models:
        model.coef_, model.intercept_ = np.zeros(4), 1.0
    return models


def simulate(policy, models, replications=500, *, seed=2024, workers=None):
    """Quarters that no policy was tuned on, the same ones for every policy."""
    plant = forecasting_plant(policy, models)
    return cb.Experiment(plant, replications=replications, window=WINDOW, seed=seed).run(
        workers=workers, on_failure="raise")[plant]


def study():
    calendar = fit()
    return {
        "Rule": (rule("No forecast"), calendar),
        "Rule and forecast": (rule("Calendar, tuned"), calendar),
        "Plan, 1 average future": (planner(1, spread=0.0), calendar),
        "  15% more demand": (buffered_planner(inflate=1.15), calendar),
        "  with safety stock": (buffered_planner(**SAFETY_STOCK), calendar),
        "Plan, 10 futures": (planner(10), calendar),
        "Plan, 100 futures": (planner(100), calendar),
        "  without the forecast": (planner(100), flat_forecast()),
    }


def main(replications=500):
    print(f"{'':<22}{'Stock':>6}{'Changes':>8}{'Lost':>6}{'Cost/week':>10}{'95th pct':>9}"
          f"{'vs rule':>8}{'95% CI':>17}")
    base = None
    costs = {}
    for name, (policy, models) in study().items():
        days = simulate(policy, models, replications)
        cost = costs[name] = days.cost.values[0]
        comparison = ""
        if base is None:
            base = cost
        else:
            change = cb.Samples(np.stack((base, cost))).compare(a=0, b=1)
            lower, upper = change.confidence_interval(0.95)
            comparison = f"{change.difference:>+8,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>17}"
        print(f"{name:<22}{days.stock.mean()[0]:>6.0f}{days.changeovers.mean()[0]:>8.1f}"
              f"{days.lost.mean()[0]:>6.1f}{cost.mean():>10,.0f}{np.quantile(cost, 0.95):>9,.0f}"
              f"{comparison}", flush=True)
    change = cb.Samples(np.stack((costs["  with safety stock"], costs["Plan, 100 futures"]))
                        ).compare(a=0, b=1)
    lower, upper = change.confidence_interval(0.95)
    print(f"\n100 futures against the safety stock: {change.difference:+,.0f} "
          f"(95% CI {lower:+,.0f} to {upper:+,.0f})")


if __name__ == "__main__":
    main()
