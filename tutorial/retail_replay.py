"""Tune a replenishment rule, replay a held-out year, then run a synthetic audit."""

import argparse
from itertools import product

import numpy as np
from scipy.stats import nbinom

import cimba as cb
from tutorial import inventory_benchmark as inv
from tutorial.retail_history import OLD, SHAPE, TRAIN, TRUE_MEAN, fit_mean, history, order, synthetic


def protection_level(mean):
    """First integer with enough probability mass over two or three weeks."""
    p = SHAPE / (SHAPE + mean)
    ratio = inv.LOST / (inv.LOST + inv.HOLD)
    levels = np.arange(int(nbinom.ppf(ratio, 3 * SHAPE, p)) + 1)
    cdf = ((1 - inv.LATE) * nbinom.cdf(levels, 2 * SHAPE, p)
           + inv.LATE * nbinom.cdf(levels, 3 * SHAPE, p))
    return int(np.searchsorted(cdf, ratio))


class Rule(cb.Model):
    trigger: cb.Param[int]
    gap: cb.Param[int]

    def __init__(self, trigger, target):
        self.trigger = trigger
        self.gap = target - trigger

    @cb.function
    def cases(self, stock: int, due: int) -> int:
        return order(stock + due, self.trigger, self.trigger + self.gap)


class Shop(cb.Model):
    rule: Rule
    opening: cb.Param[int] = inv.INITIAL_STOCK
    pending: cb.Param[int] = 0
    wanted: cb.Input[int]
    late: cb.Input[bool]
    orders: cb.Dataset = cb.Dataset()
    sales: cb.Dataset = cb.Dataset()
    cost: cb.Output[float] = 0.0
    fill: cb.Output[float]
    empty: cb.Output[int] = 0

    @cb.process
    def trade(self):
        stock, due = self.opening, self.pending
        total, missed = 0, 0
        for week in range(52):
            cases = self.rule.cases(stock, due)
            self.orders.record(cases)
            demand = self.wanted.next()
            late = self.late.next()
            stock, due, left, lost, charge = inv.advance(stock, due, cases, demand, late)
            self.sales.record(demand - lost)
            self.cost += charge
            self.empty += left == 0
            total += demand
            missed += lost
            cb.hold(1.0)
        self.fill = 1 - missed / total if total else 1.0


def run(rules, wanted, late, years, seed, opening=inv.INITIAL_STOCK, pending=0,
        capture=False):
    shop = Shop()
    shop.rule = cb.sweep(*(Rule(*pair) for pair in rules))
    shop.opening, shop.pending = int(opening), int(pending)
    shop.wanted, shop.late = wanted, late
    if capture:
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


def optimize(mean, start, years=256, evaluations=180, validation=512):
    """Search integer trigger and gap values, starting with the grid winner."""
    shop = Shop()
    shop.wanted, shop.late = sources(mean)
    shop.rule = Rule(*start)
    trigger = cb.decision(30, 100, step=1)
    gap = cb.decision(10, 70, step=1)
    shop.rule.trigger, shop.rule.gap = trigger, gap

    study = cb.Optimization(shop, minimize=lambda results: results[shop].cost,
                            replications=years, seed=49)
    initial = {trigger: start[0], gap: start[1] - start[0]}
    best = study.run(evaluations=evaluations, validation=validation,
                     initial=[initial], on_failure="raise")
    best.apply()
    rule = shop.rule
    return (rule.trigger, rule.trigger + rule.gap), best


def completions(rows, mean):
    """Draw a demand path conditional on what the old shop could sell."""
    sold, stock = rows["sold"], rows["stock"]
    capped = sold == stock
    p = SHAPE / (SHAPE + mean)
    tail = nbinom.sf(stock[capped] - 1, SHAPE, p)

    def draw(rng, length):
        demand = sold.copy()
        u = np.maximum(rng.random(len(tail)), np.finfo(float).tiny)
        demand[capped] = nbinom.isf(u * tail, SHAPE, p)
        return demand[:length]

    return cb.inputs.generated(draw, length=len(rows), tag="missing-demand", record=True)


def replay(rows, rules, wanted, draws=1, capture=False):
    if len(rows) != 52:
        raise ValueError("replay needs exactly 52 weeks")
    late = cb.inputs.trace(rows["lead"] == 2)
    return run(rules, wanted, late, draws, 46, rows["stock"][0], rows["due"][0], capture)


def check_incumbent(rows):
    """Every compatible demand path must reproduce the incumbent's sales and orders."""
    baseline = replay(rows, [OLD], cb.inputs.trace(rows["sold"]), capture=True)
    for result, column in ((baseline.orders, "cases"), (baseline.sales, "sold")):
        np.testing.assert_array_equal(result.trial(0, 0)[1], rows[column])


def saving(trials, challenger=1):
    return trials.cost.values[0] - trials.cost.values[challenger]


def euros(value):
    return f"{'-' if value < 0 else ''}€{abs(value):,.0f}"


def stress(test, rules, mean, draws=512):
    """Keep all rules fixed. Change only the distribution above the sales caps."""
    for scale in (.8, 1.0, 1.2):
        source = completions(test, mean * scale)
        yield mean * scale, replay(test, rules, source, draws=draws)


def inspect_path(rows, rules, paths, draw):
    """Re-run one recorded demand reconstruction with weekly captures enabled."""
    requests = paths.wanted.realization(0, draw)
    detail = replay(rows, rules, requests, capture=True)
    np.testing.assert_array_equal(detail.cost.values[:, 0], paths.cost.values[:, draw])
    return detail


def audit_years(rules):
    """Use the synthetic generator and a fresh seed after freezing the choices."""
    fresh = new_years(rules, TRUE_MEAN, 64, seed=47)
    bounds = []
    for year in range(64):
        wanted = fresh.wanted.prefix(0, year).astype(np.int64)
        late = fresh.late.prefix(0, year).astype(bool)
        cost, _ = inv.hindsight(wanted, late)
        bounds.append(cost)
    return fresh, np.array(bounds)


def reveal(train, test, rules, service):
    rows, truth = synthetic()
    observed = np.concatenate((train, test))
    if not np.array_equal(rows, np.column_stack([observed[k] for k in observed.dtype.names])):
        raise ValueError("the answer key applies only to the supplied synthetic ledger")
    revealed = replay(test, rules, cb.inputs.trace(truth[TRAIN:]))
    for i, rule in enumerate(rules[1:], 1):
        print(f"Revealed year {rule}: saving {euros(saving(revealed, i)[0])}")
    choices = rules + ([service] if service is not None else [])
    fresh, bounds = audit_years(choices)
    change = fresh.cost.compare(a=1, b=0)
    lo, hi = change.confidence_interval()
    print(f"Fresh years: saving €{change.difference:.0f}, 95% CI €{lo:.0f} to €{hi:.0f}")
    print(f"Hindsight €{bounds.mean():.0f} per year")
    for i, rule in enumerate(choices):
        cost, fill = fresh.cost.values[i], fresh.fill.values[i]
        print(f"{rule}: cost €{cost.mean():.0f}, fill {fill.mean():.2%}, "
              f"years at 98% {sum(fill >= .98)}/64, regret €{(cost - bounds).mean():.0f}")
    gain = fresh.cost.compare(a=2, b=1)
    lo, hi = gain.confidence_interval()
    print(f"Optimizer saving vs grid {euros(gain.difference)}, "
          f"95% CI {euros(lo)} to {euros(hi)}")
    if service is not None:
        extra = fresh.cost.compare(a=1, b=3)
        lo, hi = extra.confidence_interval()
        print(f"Service premium €{extra.difference:.0f}, 95% CI €{lo:.0f} to €{hi:.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reveal", action="store_true", help="open the synthetic answer key")
    args = parser.parse_args()
    train, test = history()
    mean = fit_mean(train["sold"], train["stock"])
    best, service = tune(mean)
    optimized, result = optimize(mean, best)
    rules = [OLD, best, optimized]
    print(f"Protection levels: sales {protection_level(train['sold'].mean())}, "
          f"corrected {protection_level(mean)}")
    print(f"Old {OLD}, selected {best}, 98% screen {service}")
    print(f"PyCimba search {optimized}, independent fitted-model cost "
          f"{euros(result.estimate.mean)} over {result.estimate.n} years")
    check_incumbent(test)
    study = new_years([OLD], mean, 256, 48, test["stock"][0], test["due"][0])
    lo, hi = np.quantile(study.empty.values[0], [.05, .95])
    print(f"Old rule: {sum(test['left'] == 0)} weeks empty, "
          f"simulated 5th to 95th percentiles {lo:g} to {hi:g}")

    capped = replay(test, rules, cb.inputs.trace(test["sold"]))
    for i, rule in enumerate(rules[1:], 1):
        print(f"Using sales as demand {rule}: saving {euros(saving(capped, i)[0])}")
    for assumed, paths in stress(test, rules, mean):
        for i, rule in enumerate(rules[1:], 1):
            saved = saving(paths, i)
            lo, hi = np.quantile(saved, [.05, .95])
            print(f"Mean {assumed:.2f} {rule}: saving {euros(saved.mean())}, "
                  f"middle 90% {euros(lo)} to {euros(hi)}")
        if assumed == mean:
            detail = inspect_path(test, rules, paths, draw=0)
            print("First six optimized orders:", detail.orders.trial(2, 0)[1][:6].astype(int).tolist())

    if args.reveal:
        reveal(train, test, rules, service)


if __name__ == "__main__":
    main()
