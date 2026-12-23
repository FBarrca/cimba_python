"""Compare weekly ordering rules and optimize the reorder point and target."""

from itertools import product

import numpy as np
from scipy.stats import nbinom

import cimba as cb
from tutorial import inventory_benchmark as inv
from tutorial.retail_history import OLD, SHAPE, Buyer, Shop, fit_mean, history, order


def protection_level(mean):
    """First integer with enough probability mass over two or three weeks."""
    p = SHAPE / (SHAPE + mean)
    ratio = inv.LOST / (inv.LOST + inv.HOLD)
    levels = np.arange(int(nbinom.ppf(ratio, 3 * SHAPE, p)) + 1)
    cdf = ((1 - inv.LATE) * nbinom.cdf(levels, 2 * SHAPE, p)
           + inv.LATE * nbinom.cdf(levels, 3 * SHAPE, p))
    return int(np.searchsorted(cdf, ratio))


class Rule(Buyer):
    trigger: cb.Param[int]
    gap: cb.Param[int]

    def __init__(self, trigger, target):
        self.trigger = trigger
        self.gap = target - trigger

    @cb.function
    def cases(self, stock: int, due: int) -> int:
        return order(stock + due, self.trigger, self.trigger + self.gap)


def run(rules, wanted, late, years, seed, opening=inv.INITIAL_STOCK, pending=0,
        capture=False):
    shop = Shop()
    shop.rule = cb.sweep(*(Rule(*pair) for pair in rules))
    shop.opening, shop.pending = int(opening), int(pending)
    shop.wanted, shop.late = wanted, late
    if capture:
        shop.stock.capture()
        shop.orders.capture()
        shop.sales.capture()
    study = cb.Experiment(shop, replications=years, seed=seed)
    return study.run(on_failure="raise")[shop]


def sources(mean):
    wanted = cb.inputs.dist.negative_binomial(successes=SHAPE, p=SHAPE / (SHAPE + mean))
    late = cb.inputs.dist.bernoulli(p=inv.LATE)
    return wanted, late


def new_years(rules, mean, years, seed, opening=inv.INITIAL_STOCK, pending=0):
    return run(rules, *sources(mean), years, seed, opening, pending)


def tune(mean, years=256):
    level = protection_level(mean)
    # Try earlier and later triggers and several gaps to spread the fixed fee.
    base = round(level / inv.PACK) * inv.PACK
    grid = [(base + shift, base + shift + gap)
            for shift, gap in product(range(-30, 21, 10), (10, 30, 50, 70))
            if base + shift > 0]
    rules = [OLD, *grid]
    train = new_years(rules, mean, years, seed=45)
    costs = train.cost.mean()
    eligible = np.flatnonzero(train.fill.mean() >= .98)
    service = rules[eligible[costs[eligible].argmin()]] if len(eligible) else None
    return rules[costs.argmin()], service


def optimize(mean, start, years=256, evaluations=180, validation=512, seed=49):
    """Search integer trigger and gap values, starting with the grid winner."""
    shop = Shop()
    shop.wanted, shop.late = sources(mean)
    shop.rule = Rule(*start)
    trigger = cb.decision(30, 100, step=1)
    gap = cb.decision(10, 70, step=1)
    shop.rule.trigger, shop.rule.gap = trigger, gap

    study = cb.Optimization(shop, minimize=lambda results: results[shop].cost,
                            replications=years, seed=seed)
    initial = {trigger: start[0], gap: start[1] - start[0]}
    best = study.run(evaluations=evaluations, validation=validation,
                     initial=[initial], on_failure="raise")
    best.apply()
    rule = shop.rule
    return (rule.trigger, rule.trigger + rule.gap), best


def choose_rules(train):
    """Fit and choose using only the weeks set aside for training."""
    mean = fit_mean(train["sold"], train["stock"])
    grid, service = tune(mean)
    optimized, result = optimize(mean, grid)
    return mean, [OLD, grid, optimized], service, result


def compare_orders(mean, rules):
    years = run(rules, *sources(mean), years=256, seed=45, capture=True)
    for i, rule in enumerate(rules):
        for field in (years.wanted, years.late):
            np.testing.assert_array_equal(field.prefix(0, 0), field.prefix(i, 0))
        orders = years.orders.trial(i, 0)[1][:6].astype(int).tolist()
        print(f"{rule}: first six orders {orders}, "
              f"cost €{years.cost.mean()[i]:,.0f}, fill {years.fill.mean()[i]:.2%}")


def main():
    train, _ = history()
    mean, rules, service, result = choose_rules(train)
    print(f"Protection levels: sales {protection_level(train['sold'].mean())}, "
          f"corrected {protection_level(mean)}")
    print(f"Old {rules[0]}, grid {rules[1]}, 98% screen {service}")
    print(f"PyCimba search {rules[2]}, independent fitted-model cost "
          f"€{result.estimate.mean:,.0f} over {result.estimate.n} years")
    compare_orders(mean, rules + ([service] if service is not None else []))


if __name__ == "__main__":
    main()
