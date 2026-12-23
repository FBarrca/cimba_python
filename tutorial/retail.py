"""From sales records to better orders. Run the capstone or import it from retail.ipynb."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
from numba.extending import register_jitable
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

import cimba as cb
from tutorial.inventory_benchmark import (
    HOLD, INITIAL_STOCK, LATE, LOST, MAX_CASES, PACK, advance, hindsight,
)


# 1. What did customers really want?
LEDGER = Path(__file__).with_name("data") / "retail.csv"
FIELDS = "week,received,stock,due,cases,lead,sold,left"
TRAIN = 104
OLD = (30, 60)              # reorder below 30 units, aim for 60
SHAPE = 4                   # assume known from similar items
TRUE_MEAN = 20              # used only to manufacture and check the example


@register_jitable
def order(position, trigger, target):
    if position >= trigger:
        return 0
    return min(MAX_CASES, (target - position + PACK - 1) // PACK)


class Buyer(cb.Model):
    @cb.function
    def cases(self, stock: int, due: int) -> int:
        return 0


class RecordedOrders(Buyer):
    orders: cb.Input[int]

    @cb.function
    def cases(self, stock: int, due: int) -> int:
        return self.orders.next()


class Shop(cb.Model):
    rule: Buyer
    weeks: cb.Param[int] = 52
    opening: cb.Param[int] = INITIAL_STOCK
    pending: cb.Param[int] = 0
    wanted: cb.Input[int]
    late: cb.Input[bool]
    received: cb.Dataset = cb.Dataset()
    stock: cb.Dataset = cb.Dataset()
    due: cb.Dataset = cb.Dataset()
    left: cb.Dataset = cb.Dataset()
    orders: cb.Dataset = cb.Dataset()
    sales: cb.Dataset = cb.Dataset()
    cost: cb.Output[float] = 0.0
    fill: cb.Output[float]
    empty: cb.Output[int] = 0

    @cb.process
    def trade(self):
        stock, due, received = self.opening, self.pending, 0
        total, missed = 0, 0
        for week in range(self.weeks):
            self.received.record(received)
            self.stock.record(stock)
            self.due.record(due)
            cases = self.rule.cases(stock, due)
            self.orders.record(cases)
            # Consume both inputs every week, even when the buyer orders nothing.
            demand = self.wanted.next()
            late = self.late.next()
            stock, due, left, lost, charge = advance(stock, due, cases, demand, late)
            self.sales.record(demand - lost)
            self.left.record(left)
            received = stock - left
            self.cost += charge
            self.empty += left == 0
            total += demand
            missed += lost
            cb.hold(1.0)
        self.fill = 1 - missed / total if total else 1.0


def replay_orders(rows):
    shop = Shop()
    shop.weeks = len(rows)
    shop.rule = RecordedOrders()
    shop.rule.orders = cb.inputs.trace(rows["cases"])
    shop.wanted = cb.inputs.trace(rows["sold"])
    shop.late = cb.inputs.trace(rows["lead"] == 2)
    for field in (shop.received, shop.stock, shop.due, shop.left):
        field.capture()
    study = cb.Experiment(shop, seed=24)
    return study.run(on_failure="raise")[shop]


def audit(rows):
    """Check inputs, then reconcile every simulated Monday against the ledger."""
    valid = ((rows["week"] == np.arange(1, len(rows) + 1))
             & (rows["cases"] >= 0) & (rows["cases"] <= MAX_CASES)
             & np.isin(rows["lead"], [1, 2])
             & (rows["sold"] >= 0) & (rows["sold"] <= rows["stock"]))
    if not valid.all():
        raise ValueError(f"cannot reconcile week {np.flatnonzero(~valid)[0] + 1}")
    out = replay_orders(rows)
    for name in ("received", "stock", "due", "left"):
        _, values = getattr(out, name).trial(0, 0)  # one sample per week
        valid &= values == rows[name]
    if not valid.all():
        raise ValueError(f"cannot reconcile week {np.flatnonzero(~valid)[0] + 1}")
    return out


def history():
    rows = np.genfromtxt(LEDGER, names=True, dtype=int, delimiter=",")
    audit(rows)
    return rows[:TRAIN], rows[TRAIN:]


def fit_mean(sold, stock):
    """Fit the mean of a negative binomial with fixed dispersion."""
    sold, stock = np.asarray(sold), np.asarray(stock)
    if sold.shape != stock.shape or np.any((sold < 0) | (sold > stock)):
        raise ValueError("sales must lie between zero and available stock")
    exact = sold < stock
    if not exact.any() or not sold.any():
        raise ValueError("need uncensored weeks and positive sales to fit demand")

    def loss(mean):
        p = SHAPE / (SHAPE + mean)
        observed = nbinom.logpmf(sold[exact], SHAPE, p)
        capped = nbinom.logsf(stock[~exact] - 1, SHAPE, p)
        return -observed.sum() - capped.sum()

    # Searching on the log scale keeps the fitted mean positive.
    result = minimize_scalar(lambda log_mean: loss(np.exp(log_mean)))
    if not result.success:
        raise ValueError("demand fit failed")
    return np.exp(result.x)


def first_deliveries(train):
    trace = replay_orders(train[:5])
    print("Monday stock:", trace.stock.trial(0, 0)[1].astype(int).tolist())
    print("Pending:     ", trace.due.trial(0, 0)[1].astype(int).tolist())
    print("Received:    ", trace.received.trial(0, 0)[1].astype(int).tolist())


def small_histories():
    print("All requests observed:     ", round(fit_mean([2, 4, 6], [8, 8, 8]), 2))
    print("Add a week with no stock:  ", round(fit_mean([2, 4, 6, 0], [8, 8, 8, 0]), 2))
    print("Sell out in the third week:", round(fit_mean([2, 4, 6], [8, 8, 6]), 2))


def report_history(train, test, mean):
    first_deliveries(train)
    sold, stock = train["sold"], train["stock"]
    print(f"Checked {len(train) + len(test)} weeks, reserved {len(test)} for replay")
    print(f"Sold out in {sum(sold == stock)} of {len(train)} training weeks")
    print(f"Mean sales {sold.mean():.2f}, fitted weekly demand {mean:.2f}")
    small_histories()


# 2. Would another buying rule have worked?
class Rule(Buyer):
    trigger: cb.Param[int]
    gap: cb.Param[int]

    def __init__(self, trigger, target):
        self.trigger = trigger
        self.gap = target - trigger

    @cb.function
    def cases(self, stock: int, due: int) -> int:
        return order(stock + due, self.trigger, self.trigger + self.gap)


def run(rules, wanted, late, years, seed, opening=INITIAL_STOCK, pending=0,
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
    late = cb.inputs.dist.bernoulli(p=LATE)
    return wanted, late


def new_years(rules, mean, years, seed, opening=INITIAL_STOCK, pending=0):
    return run(rules, *sources(mean), years, seed, opening, pending)


def protection_level(mean):
    """First integer with enough probability mass over two or three weeks."""
    p = SHAPE / (SHAPE + mean)
    ratio = LOST / (LOST + HOLD)
    levels = np.arange(int(nbinom.ppf(ratio, 3 * SHAPE, p)) + 1)
    cdf = ((1 - LATE) * nbinom.cdf(levels, 2 * SHAPE, p)
           + LATE * nbinom.cdf(levels, 3 * SHAPE, p))
    return int(np.searchsorted(cdf, ratio))


def tune(mean, years=256):
    level = protection_level(mean)
    # Try earlier and later triggers and several gaps to spread the fixed fee.
    base = round(level / PACK) * PACK
    grid = [(base + shift, base + shift + gap)
            for shift, gap in product(range(-30, 21, 10), (10, 30, 50, 70))
            if base + shift > 0]
    rules = [OLD, *grid]
    train = new_years(rules, mean, years, seed=45)
    costs = train.cost.mean()
    eligible = np.flatnonzero(train.fill.mean() >= .98)
    service = rules[eligible[costs[eligible].argmin()]] if len(eligible) else None
    return rules[costs.argmin()], service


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


def euros(value, decimals=0):
    return f"{'-' if value < 0 else ''}€{abs(value):,.{decimals}f}"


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


def check_baseline(test, rules, mean):
    check_incumbent(test)
    study = new_years([OLD], mean, 256, 48, test["stock"][0], test["due"][0])
    lo, hi = np.quantile(study.empty.values[0], [.05, .95])
    print(f"Old rule: {sum(test['left'] == 0)} weeks empty, "
          f"simulated 5th to 95th percentiles {lo:g} to {hi:g}")

    capped = replay(test, rules, cb.inputs.trace(test["sold"]))
    print("Using sales as demand:", euros(saving(capped)[0]))


def show_weekly_orders(test, rules, paths, draw=0):
    detail = inspect_path(test, rules, paths, draw)
    demand = paths.wanted.prefix(0, draw)
    print("Week  Wanted   Old stock/cases/sold   New stock/cases/sold")
    for t in range(10):
        row = f"{test['week'][t]:4}  {demand[t]:6.0f}"
        for i in range(2):
            for field in (detail.stock, detail.orders, detail.sales):
                row += f"{field.trial(i, 0)[1][t]:7.0f}"
        print(row)


def compare_replays(test, rules, mean):
    for assumed, paths in stress(test, rules, mean):
        saved = saving(paths)
        lo, hi = np.quantile(saved, [.05, .95])
        print(f"Mean {assumed:.2f}: saving {euros(saved.mean())}, "
              f"middle 90% {euros(lo)} to {euros(hi)}")
        if assumed == mean:
            show_weekly_orders(test, rules, paths)


# 3. How much should we trust the answer?
def synthetic(seed=2026):
    """Make the teaching data. Keep requests separate from the observed columns."""
    rng = np.random.default_rng(seed)
    weeks = TRAIN + 52
    wanted = rng.negative_binomial(SHAPE, SHAPE / (SHAPE + TRUE_MEAN), weeks)
    leads = 1 + (rng.random(weeks) < LATE)
    deliveries = np.zeros(weeks + 2, dtype=int)
    rows = []
    left = INITIAL_STOCK
    for t, (demand, lead) in enumerate(zip(wanted, leads)):
        stock = left + deliveries[t]
        due = deliveries[t + 1]
        cases = order(stock + due, *OLD)
        deliveries[t + lead] += PACK * cases
        sold = min(stock, demand)
        left = stock - sold
        rows.append((t + 1, deliveries[t], stock, due, cases, lead, sold, left))
    return np.array(rows), wanted


def check_year(train, test, rules):
    rows, truth = synthetic()
    observed = np.concatenate((train, test))
    if not np.array_equal(rows, np.column_stack([observed[k] for k in observed.dtype.names])):
        raise ValueError("the answer key applies only to the supplied synthetic ledger")
    requests = cb.inputs.trace(truth[TRAIN:])
    known = replay(test, rules, requests, capture=True)
    for week in (108, 113):
        t = week - TRAIN - 1
        sold = [int(known.sales.trial(i, 0)[1][t]) for i in range(len(rules))]
        print(f"Week {week}: wanted {truth[TRAIN + t]}, sold {sold}")
    print(f"Revealed saving for {rules[1]}: {euros(saving(known)[0])}")
    return known


def score_history(seed, rules, draws):
    rows, requests = synthetic(seed)
    ledger = np.rec.fromarrays(rows.T, names=FIELDS)
    train, test = ledger[:TRAIN], ledger[TRAIN:]
    mean = fit_mean(train["sold"], train["stock"])

    capped = replay(test, rules, cb.inputs.trace(test["sold"]))
    filled = replay(test, rules, completions(test, mean), draws=draws)
    known = replay(test, rules, cb.inputs.trace(requests[TRAIN:]))
    return saving(capped)[0], saving(filled).mean(), saving(known)[0]


def repeat_replays(rules, histories=100, draws=128):
    """Keep the two buyers fixed. Refit demand on the first two years of each ledger."""
    seeds = range(2027, 2027 + histories)
    return np.array([score_history(seed, rules, draws) for seed in seeds])


def report_replays(scores):
    capped, filled, truth = scores.T
    print(f"Proposed rule won {sum(truth > 0)}/{len(truth)} test years")
    for name, estimate in [("Sales", capped), ("Reconstructed", filled)]:
        correct = np.sign(estimate) == np.sign(truth)
        error = np.abs(estimate - truth)
        print(f"{name}: right sign {correct.sum()}/{len(truth)}, "
              f"mean absolute error {euros(error.mean())}")
    print("Reconstruction identified", sum((truth < 0) & (filled < 0)),
          "of", sum(truth < 0), "years the current rule won")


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


def paired_savings(fresh, a, b):
    """Row b minus row a in each shared year."""
    change = fresh.cost.compare(a=a, b=b)
    lo, hi = change.confidence_interval()
    return (f"{euros(change.difference, 2)} "
            f"(95% CI {euros(lo, 2)} to {euros(hi, 2)})")


def compare_models(rules, mean, years=4096):
    for assumed in (mean, TRUE_MEAN):
        fresh = new_years(rules, assumed, years, seed=268)
        print(f"Weekly mean {assumed:.2f}, {years:,} new years")
        print("  Current minus grid:", paired_savings(fresh, a=1, b=0))
        print("  Grid minus search: ", paired_savings(fresh, a=2, b=1))
        print("  Mean fill:", "  ".join(f"{fill:.2%}" for fill in fresh.fill.mean()))
        if len(rules) == 4:
            print("  Service minus grid:", paired_savings(fresh, a=1, b=3))


def repeat_search(mean, grid, seeds=(49, 50, 51)):
    """Repeat the search, then compare the results on the same independent years."""
    chosen = [optimize(mean, grid, seed=seed)[0] for seed in seeds]
    fresh = new_years([grid, *chosen], mean, 4096, seed=268)
    for i, (seed, rule) in enumerate(zip(seeds, chosen), 1):
        print(f"Seed {seed}, {rule}: grid minus search {paired_savings(fresh, i, 0)}")


def audit_years(rules):
    """Use the synthetic generator and a fresh seed after freezing the choices."""
    fresh = new_years(rules, TRUE_MEAN, 64, seed=47)
    bounds = []
    for year in range(64):
        wanted = fresh.wanted.prefix(0, year).astype(np.int64)
        late = fresh.late.prefix(0, year).astype(bool)
        cost, _ = hindsight(wanted, late)
        bounds.append(cost)
    return fresh, np.array(bounds)


def annual_regret(fresh, bounds):
    regret = cb.Samples(fresh.cost.values - bounds)
    if np.any(regret.values < 0):
        raise ValueError("a policy beat hindsight, check the inputs and costs")
    return regret


def report_years(rules, fresh, bounds, threshold=.98):
    regret = annual_regret(fresh, bounds)
    print(f"Hindsight {euros(bounds.mean())} per year")
    for i, rule in enumerate(rules):
        fill = fresh.fill.values[i]
        print(f"{rule}: cost {euros(fresh.cost.mean()[i])}, fill {fill.mean():.2%}, "
              f"years at {threshold:.0%} {sum(fill >= threshold)}/{len(fill)}, "
              f"regret {euros(regret.mean()[i])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", nargs="?", choices=("history", "replay", "decision", "all"),
                        default="all", help="run one chapter or the full capstone (default)")
    parser.add_argument("--searches", action="store_true", help="repeat the optimization")
    parser.add_argument("--hindsight", action="store_true", help="measure regret on 64 years")
    args = parser.parse_args()
    if args.chapter in ("history", "replay") and (args.searches or args.hindsight):
        parser.error("--searches and --hindsight need the decision chapter or the full capstone")

    train, test = history()
    mean = fit_mean(train["sold"], train["stock"])
    if args.chapter in ("history", "all"):
        report_history(train, test, mean)
        if args.chapter == "history":
            return

    grid, service = tune(mean)
    pair = [OLD, grid]
    if args.chapter in ("replay", "all"):
        print(f"Current {OLD}, proposed {grid}")
        check_baseline(test, pair, mean)
        compare_replays(test, pair, mean)
        if args.chapter == "replay":
            return

    optimized, _ = optimize(mean, grid)
    print(f"Current {OLD}, grid {grid}, search {optimized}")
    check_year(train, test, pair)
    report_replays(repeat_replays(pair))
    choices = [OLD, grid, optimized]
    if service is not None:
        choices.append(service)
    print("Fill columns:", choices)
    compare_models(choices, mean)
    if args.searches:
        repeat_search(mean, grid)
    if args.hindsight:
        fresh, bounds = audit_years(choices)
        report_years(choices, fresh, bounds)


if __name__ == "__main__":
    main()
