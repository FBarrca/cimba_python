"""Replay one held-out year with recorded sales and with reconstructed demand."""

import argparse

import numpy as np
from scipy.stats import nbinom

import cimba as cb
from tutorial.retail_history import OLD, SHAPE, fit_mean, history
from tutorial.retail_policy import new_years, run, tune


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reveal", action="store_true", help="also run the final chapter")
    args = parser.parse_args()
    train, test = history()
    mean = fit_mean(train["sold"], train["stock"])
    proposed, _ = tune(mean)
    rules = [OLD, proposed]
    print(f"Current {OLD}, proposed {proposed}")
    check_baseline(test, rules, mean)
    compare_replays(test, rules, mean)
    if args.reveal:
        from tutorial.retail_decision import evaluate
        evaluate(train, test)


if __name__ == "__main__":
    main()
