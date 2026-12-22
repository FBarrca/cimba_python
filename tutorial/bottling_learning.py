"""Chapter 23: learn which campaign works while the plant is running.

Marketing knows one campaign well and has three new ones. It can only find out
how well a new one works by using it. Run with ``python -m tutorial.bottling_learning``. It takes about a minute.
"""
# Sweeps replace Param and input values on the host; pyright types those as plain fields.
# pyright: reportAttributeAccessIssue=false

import numpy as np

import cimba as cb
from cimba import inputs

from tutorial.bottling import (
    CHANGEOVER_COST, LOST_SALE, ORDER, ORDERS_VARIED, STORAGE, Drink, Plant, bind, weekly_trend)
from tutorial.bottling_forecast import DIP, LIFT, WEEK, promotion_weeks
from tutorial.bottling_policies import MostUrgent

CAMPAIGNS = 4                           # 0 is the familiar one
GUESS, DOUBT = 1.8, 0.5                 # what we believe about a new campaign
NOISE = 0.8                             # how far one week can be from the real effect
YEAR = 52                               # weeks
MARGIN = LOST_SALE                      # euros earned per pallet, lost when we run out


def calendar(rng, n):
    """Weekly demand without campaigns, and the weeks with a promotion."""
    return np.column_stack((weekly_trend(rng, n), promotion_weeks(rng, n)[:, 1]))


def effects(rng, n):
    """How well each campaign really works. Nobody in the plant can see this."""
    return np.r_[LIFT, np.maximum(1.0, rng.normal(GUESS, DOUBT, n - 1))]


class Marketing(cb.Model):
    """Believes something about every campaign, and picks one when a drink asks."""

    bonus: cb.Param[float] = 0.0                    # how much we like what we don't know
    effect: cb.IndexedInput[float] = cb.IndexedInput(size=CAMPAIGNS)
    mean: cb.Array[float] = cb.Array([LIFT] + [GUESS] * (CAMPAIGNS - 1))
    doubt: cb.Array[float] = cb.Array([0.0] + [DOUBT] * (CAMPAIGNS - 1))
    tried: cb.Dataset
    seen: cb.Dataset

    def __init__(self):
        self.effect = inputs.generated(effects)

    @cb.function
    def choose(self) -> int:
        best = 0
        for k in range(1, CAMPAIGNS):
            if (self.mean[k] + self.bonus * self.doubt[k]
                    > self.mean[best] + self.bonus * self.doubt[best]):
                best = k
        return best

    @cb.function
    def learn(self, k: int, seen: float) -> None:
        """Move the belief towards what we saw, further if we were in doubt."""
        self.tried.record(float(k))
        self.seen.record(seen)
        weight = self.doubt[k]**2 / (self.doubt[k]**2 + NOISE**2)
        self.mean[k] += weight * (seen - self.mean[k])
        self.doubt[k] *= (1 - weight)**0.5


class TryFirst(Marketing):
    """Use every new campaign a few times, then trust the averages."""

    times: cb.Param[int] = 1
    uses: cb.Array[int] = cb.Array([0] * CAMPAIGNS)

    @cb.function
    def choose(self) -> int:
        best = 0
        for k in range(1, CAMPAIGNS):
            if self.uses[k] < self.times:
                self.uses[k] += 1
                return k
            if self.mean[k] > self.mean[best]:
                best = k
        return best


class KnownEffects(Marketing):
    """A benchmark that knows the real effects. No marketing team can do this."""

    @cb.function
    def choose(self) -> int:
        best = 0
        for k in range(1, CAMPAIGNS):
            if self.effect[k] > self.effect[best]:
                best = k
        return best


class PromotedDrink(Drink):
    marketing: cb.Ref[Marketing]
    promo: cb.Series[float] = cb.Series(step=7.0)
    lift: float = 1.0                               # what this week's campaign does

    @cb.process(priority=1)
    def promote(self):
        while True:
            if self.promo.now() > 0:
                campaign = self.marketing.choose()
                before = self.ordered
                self.lift = self.marketing.effect[campaign]
                cb.hold(WEEK)
                seen = (self.ordered - before) / (WEEK * self.demand)
                self.marketing.learn(campaign, seen)
                self.lift = DIP
            cb.hold(WEEK)
            self.lift = 1.0

    @cb.process
    def sell(self):
        while True:
            level = self.trend.now() * self.lift
            cb.hold(self.gap.next() * ORDER / (self.demand * level))
            wanted = self.size.next()
            self.ordered += wanted
            shipped = min(wanted, self.stock.level())
            if shipped > 0:
                self.stock.get(shipped)
            self.lost.record(wanted - shipped)


class CampaignPlant(Plant):
    marketing: Marketing
    weeks: cb.Param[float] = float(YEAR)
    profit: cb.Output[float]                        # euros per week

    def __init__(self, marketing=None):
        super().__init__(MostUrgent(), PromotedDrink)
        self.policy.start, self.policy.target = 7.25, 12.5
        self.marketing = marketing or Marketing()
        for drink in self.drinks:
            drink.marketing = self.marketing

    @cb.on_end
    def score(self):
        shipped = stock = 0.0
        for drink in self.drinks:
            shipped += drink.ordered - drink.lost.sample_mean() * drink.lost.sample_count()
            stock += drink.stock.mean_level()
        self.profit = (MARGIN * shipped - CHANGEOVER_COST * self.changes.sample_count()
                       ) / self.weeks - 7 * STORAGE * stock


def simulate(marketing, weeks=YEAR, replications=2000, *, seed=8, workers=None):
    """Start on day one of a new campaign list, and count everything until the end."""
    plant = bind(CampaignPlant(marketing), orders=ORDERS_VARIED)
    plant.weeks = float(weeks)
    for drink in plant.drinks:
        source = inputs.generated(calendar, columns=("trend", "promo"), length=weeks + 1)
        drink.trend, drink.promo = source["trend"], source["promo"]
    return plant, cb.Experiment(plant, replications=replications, seed=seed,
                                window=cb.Window(duration=7.0 * weeks)).run(
                                    workers=workers, on_failure="raise")


def strength(levels=(1.0, 1.5, 2.0, 2.5, 3.0), replications=500):
    """Profit per week if every campaign had the same effect."""
    marketing = Marketing()
    marketing.effect = cb.sweep(*[inputs.trace([x] * CAMPAIGNS) for x in levels])
    plant, results = simulate(marketing, replications=replications)
    return levels, results[plant].profit.mean()


BONUSES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def horizons(weeks, replications=1000):
    """Profit with each bonus minus profit with the familiar campaign only."""
    marketing = Marketing()
    marketing.bonus = cb.sweep(*BONUSES)
    plant, results = simulate(marketing, weeks, replications, seed=7)
    changes = [results[plant].profit.compare(a=0, b=k) for k in range(1, len(BONUSES))]
    return ([0.0] + [change.difference for change in changes],
            [(0.0, 0.0)] + [change.confidence_interval(0.95) for change in changes])


def policies():
    rivals = {"Familiar only": Marketing(), "Try each once": TryFirst(),
              "Try each three times": TryFirst(), "Bonus for doubt": Marketing(),
              "Known effects": KnownEffects()}
    rivals["Try each three times"].times = 3
    rivals["Bonus for doubt"].bonus = 0.5
    return rivals


def compare(replications=2000):
    """Yield every policy's profit in the same years."""
    for name, marketing in policies().items():
        plant, results = simulate(marketing, replications=replications)
        yield name, results[plant].profit.values[0]


def one_year(replication=0, bonus=0.5):
    """The campaigns tried in one year, and what was seen each time."""
    marketing = Marketing()
    marketing.bonus = bonus
    marketing.tried, marketing.seen = cb.Dataset(), cb.Dataset()
    marketing.tried.capture()
    marketing.seen.capture()
    _, results = simulate(marketing, replications=replication + 1)
    log = results[marketing]
    return log.tried.trial(0, replication)[1].astype(int), log.seen.trial(0, replication)[1]


def beliefs(tried, seen):
    """Mean and doubt of every campaign before the first promotion and after each one."""
    mean = np.array([LIFT] + [GUESS] * (CAMPAIGNS - 1))
    doubt = np.array([0.0] + [DOUBT] * (CAMPAIGNS - 1))
    history = [(mean.copy(), doubt.copy())]
    for k, value in zip(tried, seen):
        weight = doubt[k]**2 / (doubt[k]**2 + NOISE**2)
        mean[k] += weight * (value - mean[k])
        doubt[k] *= (1 - weight)**0.5
        history.append((mean.copy(), doubt.copy()))
    return np.array(history)


def main():
    levels, profit = strength()
    print("Effect of a campaign " + "".join(f"{x:>9}" for x in levels))
    print("Profit per week      " + "".join(f"{x:>9,.0f}" for x in profit))

    print("\nProfit per week against the familiar campaign only")
    print(f"{'Bonus':<12}" + "".join(f"{bonus:>7}" for bonus in BONUSES))
    for name, weeks in (("A quarter", 13), ("A year", YEAR), ("Two years", 2 * YEAR)):
        print(f"{name:<12}" + "".join(f"{x:>+7,.0f}" for x in horizons(weeks)[0]))

    print(f"\n{'':<22}{'Profit/week':>12}{'vs familiar':>13}{'95% CI':>18}")
    base = None
    for name, profit in compare():
        line = f"{name:<22}{profit.mean():>12,.0f}"
        if base is None:
            base = profit
        else:
            saving = profit - base
            error = 1.96 * saving.std(ddof=1) / len(saving)**0.5
            line += (f"{saving.mean():>+13,.0f}"
                     f"{f'{saving.mean() - error:+,.0f} to {saving.mean() + error:+,.0f}':>18}")
        print(line)


if __name__ == "__main__":
    main()
