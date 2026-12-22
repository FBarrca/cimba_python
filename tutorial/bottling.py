"""Chapter 7: one bottling line, five drinks, and a plan built on averages.

The same plant runs on averages, then with one kind of variability added at a
time. The data are illustrative. Run with ``python -m tutorial.bottling``.
"""

import numpy as np

import cimba as cb
from cimba import inputs

# Time is in days. Quantities are in pallets.
DRINKS = ("Cola", "Lemon", "Orange", "Tonic", "Ginger")
DEMAND = (40.0, 25.0, 15.0, 8.0, 5.0)       # mean pallets a day
ORDER = 4                                   # mean pallets per order
LINE_RATE = 120.0                           # pallets a day while running
TANK = 20                                   # pallets per tank, the smallest run
CHANGEOVER = 5 / 24
UPTIME, REPAIR = 40 / 24, 3 / 24            # running time between stops, and each stop

STORAGE = 1.0                               # euros per pallet per day
LOST_SALE = 120.0                           # euros per pallet
CHANGEOVER_COST = 800.0
WEEKS = 12
WINDOW = cb.Window(warmup=28.0, duration=7.0 * WEEKS)


class Drink(cb.Model):
    demand: cb.Param[float]                 # mean pallets a day
    stock: cb.FractionalContainer
    gap: cb.Input[float]                    # time between orders, 1 is the mean
    size: cb.Input[float]                   # pallets in an order
    trend: cb.Series[float] = cb.Series(step=7.0)   # this week's demand, 1 is the mean
    ordered: float = 0.0                    # pallets ordered so far, shipped or not
    outlook: float = 1.0                    # expected demand, 1 is the mean (chapter 10)
    lost: cb.Dataset
    lost_share: cb.Output[float]            # lost pallets over mean demand

    def __init__(self, demand):
        self.demand = demand

    @cb.on_start
    def fill(self):
        self.stock.put(6.0 * self.demand)

    @cb.process
    def sell(self):
        while True:
            cb.hold(self.gap.next() * ORDER / (self.demand * self.trend.now()))
            wanted = self.size.next()
            self.ordered += wanted
            shipped = min(wanted, self.stock.level())
            if shipped > 0:
                self.stock.get(shipped)
            self.lost.record(wanted - shipped)

    @cb.function
    def cover(self) -> float:
        """Days the stock lasts at mean demand."""
        return self.stock.level() / self.demand

    @cb.on_end
    def measure(self):
        lost = self.lost.sample_mean() * self.lost.sample_count()
        self.lost_share = lost / (7 * WEEKS * self.demand)


class Policy(cb.Model):
    """Decides what the line does next. This one never makes anything."""

    plant: cb.Ref["Plant"]

    def attached(self, owner, field):
        assert isinstance(owner, Plant)
        self.plant = owner

    @cb.function
    def next_drink(self) -> int:
        """The drink for the next tank, or -1 to leave the line idle."""
        return -1


class FixedSequence(Policy):
    """Cola, Lemon, Orange, Tonic, Ginger, then round again."""

    start: cb.Param[float] = 2.5            # days of cover that trigger a run
    target: cb.Param[float] = 8.5           # days of cover that end it

    @cb.function
    def next_drink(self) -> int:
        plant = self.plant
        if plant.running and plant.drinks[plant.setup].cover() < self.target:
            return plant.setup
        following = (plant.setup + 1) % len(plant.drinks)
        return following if plant.drinks[following].cover() < self.start else -1


class Plant(cb.Model):
    drinks: list[Drink]
    policy: Policy
    changeover: cb.Input[float]
    uptime: cb.Input[float]
    repair: cb.Input[float]
    setup: int = 0                          # the drink the line is set up for
    running: bool = False                   # False while the line is idle
    changes: cb.Dataset

    changeovers: cb.Output[float]           # per week
    lost: cb.Output[float]                  # pallets per week
    stock: cb.Output[float]
    cost: cb.Output[float]                  # euros per week

    def __init__(self, policy=None, drink=Drink):
        self.drinks = [drink(demand) for demand in DEMAND]
        self.policy = policy or FixedSequence()

    @cb.process
    def bottle(self):
        until_stop = self.uptime.next()
        while True:
            choice = self.policy.next_drink()
            if choice < 0:
                self.running = False
                cb.hold(1 / 24)
                continue
            self.running = True
            if choice != self.setup:
                self.setup = choice
                self.changes.record(1.0)
                cb.hold(self.changeover.next())
            for _ in range(TANK):
                cb.hold(1 / LINE_RATE)
                self.drinks[choice].stock.put(1.0)
                until_stop -= 1 / LINE_RATE
                if until_stop <= 0:
                    cb.hold(self.repair.next())
                    until_stop = self.uptime.next()

    @cb.on_end
    def measure(self):
        self.changeovers = self.changes.sample_count() / WEEKS
        self.lost = 0.0
        self.stock = 0.0
        for i in range(len(self.drinks)):
            drink = self.drinks[i]
            self.lost += drink.lost.sample_mean() * drink.lost.sample_count() / WEEKS
            self.stock += drink.stock.mean_level()
        self.cost = (7 * STORAGE * self.stock + LOST_SALE * self.lost
                     + CHANGEOVER_COST * self.changeovers)


def weekly_trend(rng, n):
    """Demand relative to its mean. High and low weeks tend to follow each other."""
    memory, spread = 0.7, 0.35
    level = np.empty(n)
    level[0] = rng.normal(0, spread)
    for week in range(1, n):
        level[week] = memory * level[week - 1] + rng.normal(0, spread * (1 - memory**2)**0.5)
    return np.exp(level - spread**2 / 2)


def always(value):
    return inputs.trace([value], on_exhausted="wrap")


LINE_AVERAGE = dict(changeover=always(CHANGEOVER),
                    uptime=always(UPTIME),
                    repair=always(REPAIR))
LINE_VARIED = dict(changeover=inputs.dist.gamma(shape=4, scale=CHANGEOVER / 4),
                   uptime=inputs.dist.exponential(mean=UPTIME),
                   repair=inputs.dist.exponential(mean=REPAIR))
ORDERS_AVERAGE = dict(gap=always(1.0), size=always(ORDER))
ORDERS_VARIED = dict(gap=inputs.dist.exponential(mean=1.0),
                     size=inputs.dist.dice(low=1, high=2 * ORDER - 1))
STEADY = dict(trend=always(1.0))
SHIFTING = dict(trend=inputs.generated(weekly_trend))

SCENARIOS = {
    "Everything average": (LINE_AVERAGE, ORDERS_AVERAGE | STEADY),
    "+ line stops vary": (LINE_VARIED, ORDERS_AVERAGE | STEADY),
    "+ orders vary": (LINE_VARIED, ORDERS_VARIED | STEADY),
    "+ demand shifts": (LINE_VARIED, ORDERS_VARIED | SHIFTING),
}


def bind(plant, line=LINE_VARIED, orders=ORDERS_VARIED | SHIFTING):
    for name, source in line.items():
        setattr(plant, name, source)
    for drink in plant.drinks:
        for name, source in orders.items():
            setattr(drink, name, source)
    return plant


def tune(policy, scenario="+ demand shifts", *, replications=100,
         changeover=None, workers=None):
    """Find the start and target with the lowest cost, and write them into the policy."""
    policy.start = cb.decision(0.25, 15.0, step=0.25)
    policy.target = cb.decision(1.0, 25.0, step=0.25)
    plant = bind(Plant(policy), *SCENARIOS[scenario])
    if changeover is not None:
        plant.changeover = changeover
    best = cb.Optimization(plant, minimize=lambda results: results[plant].cost,
                           replications=replications, window=WINDOW, seed=11).run(
                               evaluations=300, workers=workers)
    best.apply()
    return best


def simulate(plant, replications=2000, *, seed=99, workers=None):
    return cb.Experiment(plant, replications=replications, window=WINDOW, seed=seed).run(
        workers=workers, on_failure="raise")


def report(name, outputs, point=0):
    print(f"{name:<22}{outputs.stock.mean()[point]:>7.0f}{outputs.changeovers.mean()[point]:>12.1f}"
          f"{outputs.lost.mean()[point]:>7.1f}{outputs.cost.mean()[point]:>11,.0f}"
          f"{outputs.cost.quantile(0.95)[point]:>10,.0f}")


HEADER = f"{'':<22}{'Stock':>7}{'Changeovers':>12}{'Lost':>7}{'Cost/week':>11}{'95th pct':>10}"


def main():
    demand = sum(DEMAND)
    print(f"Line busy bottling: {demand / LINE_RATE:.0%}, "
          f"with stops: {demand / LINE_RATE * (1 + REPAIR / UPTIME):.0%}")
    plan = FixedSequence()
    tune(plan, "Everything average", replications=1)
    print(f"Plan tuned on averages: start at {plan.start:g} days, stop at {plan.target:g}")
    print(HEADER)
    for name, (line, orders) in SCENARIOS.items():
        plant = bind(Plant(plan), line, orders)
        report(name, simulate(plant)[plant])


if __name__ == "__main__":
    main()
