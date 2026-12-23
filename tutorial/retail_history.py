"""Reconcile the synthetic order ledger and fit weekly demand from censored sales."""

from pathlib import Path

import numpy as np
from numba.extending import register_jitable
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

import cimba as cb
from tutorial.inventory_benchmark import INITIAL_STOCK, LATE, MAX_CASES, PACK, advance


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


def main():
    train, test = history()
    first_deliveries(train)
    sold, stock = train["sold"], train["stock"]
    print(f"Checked {len(train) + len(test)} weeks, reserved {len(test)} for replay")
    print(f"Sold out in {sum(sold == stock)} of {len(train)} training weeks")
    print(f"Mean sales {sold.mean():.2f}, fitted weekly demand {fit_mean(sold, stock):.2f}")
    small_histories()


if __name__ == "__main__":
    main()
