"""Reconcile the synthetic order ledger and fit weekly demand from censored sales."""

from pathlib import Path

import numpy as np
from numba.extending import register_jitable
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

from tutorial.inventory_benchmark import INITIAL_STOCK, LATE, MAX_CASES, PACK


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


def synthetic():
    """Make the teaching data. Keep requests separate from the observed columns."""
    rng = np.random.default_rng(2026)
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


def audit(rows):
    """Rebuild the ledger using only receipts, sales and actual purchase orders."""
    stock, due = INITIAL_STOCK, 0
    receipt = 0
    for t, row in enumerate(rows, 1):
        week, received, available, pending, cases, lead, sold, left = row
        if (week != t or received != receipt or available != stock or pending != due
                or not 0 <= cases <= MAX_CASES or lead not in (1, 2)
                or not 0 <= sold <= stock or left != stock - sold):
            raise ValueError(f"cannot reconcile week {t}")
        receipt = due + (PACK * cases if lead == 1 else 0)
        due = PACK * cases if lead == 2 else 0
        stock = left + receipt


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


def main():
    train, test = history()
    sold, stock = train["sold"], train["stock"]
    print(f"Checked {len(train) + len(test)} weeks, reserved {len(test)} for replay")
    print(f"Sold out in {sum(sold == stock)} of {len(train)} training weeks")
    print(f"Mean sales {sold.mean():.2f}, fitted weekly demand {fit_mean(sold, stock):.2f}")


if __name__ == "__main__":
    main()
