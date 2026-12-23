"""Simulate one order and a two-item invoice. Run with python -m tutorial.retail_order."""

from itertools import product

import numpy as np
from scipy.stats import lognorm, norm

import cimba as cb


# PyCimba's lognormal input takes the mean and standard deviation of log demand.
MEAN, CV = 100.0, 0.45
SIGMA = np.sqrt(np.log1p(CV ** 2))
MU = np.log(MEAN) - SIGMA ** 2 / 2


class Shelf(cb.Model):
    stock: cb.Param[int]
    short: cb.Param[float] = 4.0
    demand: cb.Input[float] = cb.inputs.dist.lognormal(mean=MU, sigma=SIGMA)
    cost: cb.Output[float]

    @cb.process
    def sell(self):
        balance = self.stock - self.demand.next()
        self.cost = max(balance, 0.0) + self.short * max(-balance, 0.0)


def one_day(requests=120.0):
    shelf = Shelf()
    shelf.stock = cb.sweep(100, 131)
    shelf.demand = cb.inputs.trace([requests])
    trials = cb.Experiment(shelf, seed=21).run(on_failure="raise")[shelf]
    return trials.cost.values[:, 0]


def compare(levels, short=4.0, draws=20_000, seed=21):
    shelf = Shelf()
    shelf.stock = cb.sweep(*levels)
    shelf.short = short
    study = cb.Experiment(shelf, replications=draws, seed=seed)
    return study.run(on_failure="raise")[shelf]


MENU = [0] + list(range(24, 145, 12))  # two to twelve cases, or skip


def baskets(minimum=300, fee=20, draws=20_000):
    """Reuse each simulated shelf in every legal basket that contains it."""
    a = compare([15 + q for q in MENU], short=4.0, draws=draws, seed=22)
    b = compare([80 + q for q in MENU], short=1.0, draws=draws, seed=23)
    choices, rows = [], []
    for i, j in product(range(len(MENU)), repeat=2):
        x, y = MENU[i], MENU[j]
        spend = 2 * (x + y)
        if 0 < spend < minimum:
            continue
        choices.append((x, y))
        rows.append(a.cost[i] + b.cost[j] + fee * (spend > 0))
    return choices, cb.Samples(np.stack(rows))


# Independent analytic checks for this particular demand distribution.
DEMAND = lognorm(s=SIGMA, scale=np.exp(MU))


def target(short, surplus=1.0):
    return DEMAND.ppf(short / (short + surplus))


def expected_cost(stock, short, surplus=1.0):
    """Integrate both tails of the lognormal without sampling."""
    with np.errstate(divide="ignore"):  # zero on hand gives z = -infinity
        z = (np.log(stock) - MU) / SIGMA
    sold = MEAN * norm.cdf(z - SIGMA) + stock * norm.sf(z)
    return short * (MEAN - sold) + surplus * (stock - sold)


def purchase(minimum=300, fee=20):
    """Exact basket optimum to check the simulation."""
    a = {q: expected_cost(15 + q, short=4) for q in MENU}
    b = {q: expected_cost(80 + q, short=1) for q in MENU}
    return min((a[x] + b[y] + fee * (x + y > 0), x, y)
               for x, y in product(MENU, repeat=2) if x + y == 0 or 2 * (x + y) >= minimum)


def compare_shelves(short=4.0):
    levels = [80, 100, 120, 131, 140, 160]
    trials = compare(levels, short=short)
    print("Stock    Mean cost")
    for stock, cost in zip(levels, trials.cost.mean()):
        print(f"{stock:5}    €{cost:.2f}")
    # Compare two prespecified levels on the very same demand draws.
    saved = trials.cost.compare(a=levels.index(131), b=levels.index(100))
    lo, hi = saved.confidence_interval()
    print(f"100 to 131: save €{saved.difference:.2f}, 95% CI €{lo:.2f} to €{hi:.2f}")
    optimum = target(short)
    print(f"Continuous check: {optimum:.2f} units, €{expected_cost(optimum, short):.2f}")


def compare_invoices():
    for minimum in (0, 300, 600):
        choices, costs = baskets(minimum)
        best = costs.mean().argmin()
        x, y = choices[best]
        print(f"Minimum €{minimum}: buy {x} A and {y} B, invoice €{2*(x+y)}, "
              f"simulated cost €{costs.mean()[best]:.2f}")


def main():
    requests = 120.0
    print(f"Costs for {requests:g} requests:", one_day(requests))
    compare_shelves()
    compare_invoices()


if __name__ == "__main__":
    main()
