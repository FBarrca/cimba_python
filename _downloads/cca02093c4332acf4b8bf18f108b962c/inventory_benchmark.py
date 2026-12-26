"""Compare four replenishment policies in one store and measure regret in hindsight.

Run with uv run --extra highs python -m tutorial.inventory_benchmark.
"""

import numpy as np
import pyomo.environ as pyo
from numba import njit

import cimba as cb


# The calendar is public. This week's demand and delivery delay are not.
FORECAST = np.array([24, 24, 26, 28, 30, 34, 40, 46, 40, 34, 28, 24, 22])
PACK, MAX_CASES = 10, 8
INITIAL_STOCK = 60
HOLD, LOST, ORDER = 1, 9, 60
LATE = 0.30                  # two weeks instead of one
HORIZON = 3                  # delivery weeks in the MILP
DEPTH = 6                    # selling weeks in the rollout
NAMES = ("Min/max", "Rolling MILP", "Buffered MILP", "Lookahead")


@njit
def demand(week, error):
    forecast = FORECAST[week % len(FORECAST)]
    return max(0, round(forecast * (1.0 + 0.3 * error)))


@njit
def advance(stock, due, cases, wanted, late, price=LOST):
    """Sell from stock, then receive shipments due at the next review."""
    left = max(0, stock - wanted)
    lost = max(0, wanted - stock)
    cost = HOLD * left + price * lost + ORDER * (cases > 0)
    units = PACK * cases
    arriving = due + (0 if late else units)
    return left + arriving, units if late else 0, left, lost, cost


class Policy(cb.Model):
    @cb.function
    def order(self, week: int, stock: int, due: int, price: int) -> int:
        """Return this week's order in whole cases."""
        return 0


class Store(cb.Model):
    policy: Policy
    weeks: cb.Param[int] = 52
    price: cb.Param[int] = LOST       # euros per unit of unmet demand
    error: cb.Input[float] = cb.inputs.dist.normal()
    delay: cb.Input[float] = cb.inputs.dist.uniform()
    orders: cb.Dataset = cb.Dataset()
    unit_penalty: cb.Output[int]
    cost: cb.Output[float] = 0.0
    mean_stock: cb.Output[float] = 0.0
    fill: cb.Output[float]
    order_count: cb.Output[int] = 0

    @cb.process
    def trade(self):
        self.unit_penalty = self.price   # keep the price with the paths for hindsight
        stock, due = INITIAL_STOCK, 0
        total, missed = 0, 0
        for week in range(self.weeks):
            cases = self.policy.order(week, stock, due, self.price)
            self.orders.record(cases)
            # Consume both inputs once per calendar week, even without an order.
            wanted = demand(week, self.error.next())
            late = self.delay.next() < LATE
            stock, due, left, lost, cost = advance(stock, due, cases, wanted, late, self.price)
            self.cost += cost
            self.mean_stock += left
            self.order_count += cases > 0
            total += wanted
            missed += lost
            cb.hold(1.0)
        self.mean_stock /= self.weeks
        self.fill = 1.0 - missed / total if total else 1.0


@njit
def min_max(week, position, minimum, maximum):
    forecast = FORECAST[week % len(FORECAST)]
    if position >= minimum * forecast:
        return 0
    return min(MAX_CASES, int(np.ceil((maximum * forecast - position) / PACK)))


class MinMax(Policy):
    minimum: cb.Param[float]
    maximum: cb.Param[float]

    def __init__(self, minimum, maximum):
        self.minimum = minimum
        self.maximum = maximum

    @cb.function
    def order(self, week: int, stock: int, due: int, price: int) -> int:
        return min_max(week, stock + due, self.minimum, self.maximum)


def planning_problem():
    """Plan case counts assuming each new order arrives in one week."""
    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, HORIZON - 1)
    m.need = pyo.Param(m.T, mutable=True)
    m.price = pyo.Param(mutable=True)
    m.cases = pyo.Var(m.T, domain=pyo.NonNegativeIntegers, bounds=(0, MAX_CASES))
    m.place = pyo.Var(m.T, domain=pyo.Binary)
    m.left = pyo.Var(m.T, domain=pyo.NonNegativeReals)
    m.lost = pyo.Var(m.T, domain=pyo.NonNegativeReals)

    def balance(m, t):
        before = m.left[t - 1] if t else 0
        return before + PACK * m.cases[t] - m.need[t] == m.left[t] - m.lost[t]

    m.balance = pyo.Constraint(m.T, rule=balance)
    m.link = pyo.Constraint(m.T, rule=lambda m, t: m.cases[t] <= MAX_CASES * m.place[t])
    # All costs are whole euros. Break ties in favor of a smaller first order.
    m.cost = pyo.Objective(expr=sum(HOLD * m.left[t] + m.price * m.lost[t] + ORDER * m.place[t]
                                    for t in m.T) + 0.001 * m.cases[0])
    return m


class Rolling(Policy):
    buffer: cb.Param[int]

    def __init__(self, buffer=0):
        self.buffer = buffer

    @cb.solvers.highs(planning_problem(), mip_gap=0.0, warm_start=False)
    def plan(self, m, week: int, stock: int, due: int, price: int):
        m.price = price
        # Today's demand happens before the first order can arrive.
        available = max(0, stock - FORECAST[week % len(FORECAST)]) + due
        m.need[0] = FORECAST[(week + 1) % len(FORECAST)] + self.buffer - available
        for t in range(1, HORIZON):
            m.need[t] = FORECAST[(week + t + 1) % len(FORECAST)]

    @cb.function
    def order(self, week: int, stock: int, due: int, price: int) -> int:
        return self.plan(week, stock, due, price).cases[0]


@njit
def rollout(week, stock, due, first, wanted, late, minimum, maximum, price=LOST):
    """Try one order and then follow min/max in this imagined future."""
    cost = 0
    for t in range(DEPTH):
        cases = first if t == 0 else min_max(week + t, stock + due, minimum, maximum)
        stock, due, _, _, charge = advance(stock, due, cases, wanted[t], late[t], price)
        cost += charge
    return cost


class Lookahead(MinMax):
    futures: cb.Param[int] = 32

    @cb.function
    def order(self, week: int, stock: int, due: int, price: int) -> int:
        scores = np.zeros(MAX_CASES + 1)
        wanted = np.empty(DEPTH, dtype=np.int64)
        late = np.empty(DEPTH, dtype=np.bool_)
        for _ in range(self.futures):
            # The policy's random stream is independent of the store's inputs.
            for t in range(DEPTH):
                wanted[t] = demand(week + t, cb.random.normal())
                late[t] = cb.random.bernoulli(LATE)
            for cases in range(MAX_CASES + 1):
                scores[cases] += rollout(week, stock, due, cases, wanted, late,
                                         self.minimum, self.maximum, price)
        return int(np.argmin(scores))


def compare(*policies, replications, seed, workers=None, price=LOST):
    shop = Store()
    shop.price = price
    shop.policy = cb.sweep(*policies)
    results = cb.Experiment(shop, replications=replications, seed=seed).run(
        workers=workers, on_failure="raise")
    return results[shop]


def training_grid(replications=12, workers=None, price=LOST):
    """Run both grids on the same training years."""
    rules = [MinMax(minimum=s, maximum=s + gap)
             for s in (2.0, 2.5, 3.0) for gap in (1.0, 2.0)]
    plans = [Rolling(buffer=b) for b in range(0, 51, 10)]
    trials = compare(*rules, *plans, replications=replications, seed=11,
                     workers=workers, price=price)
    return rules, plans, trials


def winners(rules, plans, trials, target=0.0):
    """Minimize training cost within each grid, subject to mean annual fill."""
    costs, fills = trials.cost.mean(), trials.fill.mean()

    def cheapest(grid, offset):
        eligible = [i for i in range(len(grid)) if fills[offset + i] >= target]
        if not eligible:
            return None
        return grid[min(eligible, key=lambda i: costs[offset + i])]

    return cheapest(rules, 0), cheapest(plans, len(rules))


def tune(replications=12, workers=None, price=LOST):
    return winners(*training_grid(replications, workers, price))


def policies(rule, plan):
    lookahead = Lookahead(minimum=rule.minimum, maximum=rule.maximum)
    return rule, Rolling(), plan, lookahead


def benchmark(training=12, testing=64, workers=None, price=LOST):
    rule, plan = tune(training, workers, price)
    trials = compare(*policies(rule, plan),
                     replications=testing, seed=99, workers=workers, price=price)
    return rule, plan, trials


@njit
def hindsight(wanted, late, price=LOST):
    """Minimum cost and weekly case counts for one known demand and delay path."""
    weeks = len(wanted)
    if len(late) != weeks:
        raise ValueError("need a delay for every week of demand")

    # State at review: units on hand and cases due next Monday. Even if we
    # never sell anything, each past order can add at most MAX_CASES cases.
    capacity = PACK * MAX_CASES
    size = INITIAL_STOCK + weeks * capacity + 1
    future = np.zeros((size, MAX_CASES + 1))  # no cost or credit after the last week
    current = np.empty_like(future)
    choice = np.empty((weeks, size, MAX_CASES + 1), dtype=np.int32)

    for t in range(weeks - 1, -1, -1):
        if wanted[t] < 0:
            raise ValueError("demand must be nonnegative")
        # Only a delayed order from last week can still be outstanding.
        max_pending = MAX_CASES if t > 0 and late[t - 1] else 0
        for pending in range(max_pending + 1):
            due = PACK * pending
            for stock in range(INITIAL_STOCK + t * capacity - due + 1):
                best = np.inf
                for cases in range(MAX_CASES + 1):
                    shelf, pipeline, _, _, cost = advance(stock, due, cases, wanted[t],
                                                          late[t], price)
                    total = cost + future[shelf, pipeline // PACK]
                    if total < best:
                        best = total
                        choice[t, stock, pending] = cases
                current[stock, pending] = best
        future, current = current, future

    # Follow the optimal choices forward from the store's actual opening state.
    orders = np.empty(weeks, dtype=np.int64)
    stock, due = INITIAL_STOCK, 0
    for t in range(weeks):
        orders[t] = choice[t, stock, due // PACK]
        stock, due, _, _, _ = advance(stock, due, orders[t], wanted[t], late[t], price)
    return future[INITIAL_STOCK, 0], orders


def hindsight_and_regret(trials):
    """Solve each shared test year once at the price used in the experiment."""
    price = int(trials.unit_penalty.values[0, 0])
    if not np.all(trials.unit_penalty.values == price):
        raise ValueError("use one shortage price for all policies and years")
    bounds = np.empty(trials.cost.shape[1])
    for year in range(len(bounds)):
        errors = trials.error.prefix(0, year)
        late = trials.delay.prefix(0, year) < LATE
        wanted = np.array([demand(t, error) for t, error in enumerate(errors)])
        bounds[year], _ = hindsight(wanted, late, price)
    regret = cb.Samples(trials.cost.values - bounds)
    if np.any(regret.values < 0):
        raise ValueError("policy beat hindsight, check the paths and cost accounting")
    return bounds, regret


def main():
    rule, plan, trials = benchmark()
    print(f"Min/max: {rule.minimum:g}/{rule.maximum:g} weeks, buffer: {plan.buffer} units")
    print("Policy          Cost/year   Stock   Fill   Orders   Change vs min/max (95% CI)")
    costs, stocks = trials.cost.mean(), trials.mean_stock.mean()
    fills, orders = trials.fill.mean(), trials.order_count.mean()
    for i, name in enumerate(NAMES):
        change = "      -"
        if i:
            paired = trials.cost.compare(a=0, b=i)
            lower, upper = paired.confidence_interval(0.95)
            change = f"{paired.difference:+7.1f} ({lower:+.1f} to {upper:+.1f})"
        print(f"{name:15} {costs[i]:9.1f} {stocks[i]:7.1f}"
              f" {fills[i]:6.1%} {orders[i]:7.1f}  {change}")

    bounds, regret = hindsight_and_regret(trials)
    summary = regret.summary()
    lower, upper = summary.confidence_interval(0.95)
    print(f"\nMean hindsight cost/year: {bounds.mean():.1f} euros")
    print("Policy          Regret/year (95% CI, euros)")
    for i, name in enumerate(NAMES):
        print(f"{name:15} {summary.mean[i]:8.1f}    ({lower[i]:.1f} to {upper[i]:.1f})")


if __name__ == "__main__":
    main()
