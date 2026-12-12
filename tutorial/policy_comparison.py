"""Compare inventory policies written as polymorphic functions.

A store reviews its stock every day and asks its replenishment policy how much
to order. The policy is a child model whose ``order_quantity`` is a
``@cb.function``; each policy class overrides it, and a policy may even run its
own processes. The store's process never changes. Sweeping the ``policy`` child
runs every policy in one experiment: each trial contains only the policy of
its design point, and every policy sees the same demand and lead times
(common random numbers), so the comparison is paired.
"""

import argparse

import cimba as cb
from cimba import inputs


class Policy(cb.Model):
    """How much to order, given stock on hand and the inventory position."""

    @cb.function
    def order_quantity(self, on_hand: float, position: float) -> float:
        return 0.0


class OrderUpTo(Policy):
    """Every day, order back up to a fixed level."""

    level: cb.Param[float] = 90.0

    @cb.function
    def order_quantity(self, on_hand: float, position: float) -> float:
        return max(0.0, self.level - position)


class MinMax(Policy):
    """When the position falls to the minimum, order up to the maximum."""

    minimum: cb.Param[float] = 40.0
    maximum: cb.Param[float] = 120.0

    @cb.function
    def order_quantity(self, on_hand: float, position: float) -> float:
        if position <= self.minimum:
            return self.maximum - position
        return 0.0


class FixedQuantity(Policy):
    """When the position falls to the reorder point, order a fixed batch."""

    reorder_point: cb.Param[float] = 45.0
    batch: cb.Param[float] = 80.0

    @cb.function
    def order_quantity(self, on_hand: float, position: float) -> float:
        return self.batch if position <= self.reorder_point else 0.0


class PeriodicReview(Policy):
    """Review once a week (its own process) and order back up to a level."""

    level: cb.Param[float] = 130.0
    period: cb.Param[float] = 7.0
    due: bool = False

    @cb.process
    def clock(self):
        while True:
            cb.hold(self.period)
            self.due = True

    @cb.function
    def order_quantity(self, on_hand: float, position: float) -> float:
        if not self.due:
            return 0.0
        self.due = False
        return max(0.0, self.level - position)


class Delivery(cb.Model):
    """An order on its way: it arrives after a random lead time."""

    store: cb.Ref["Store"]
    quantity: float

    @cb.process
    def arrive(self):
        cb.hold(self.store.lead_time.next())
        self.store.on_hand += self.quantity
        cb.release(self)


class Store(cb.Model):
    policy: Policy
    demand: cb.Input[float] = inputs.dist.gamma(shape=2.0, scale=6.0)
    lead_time: cb.Input[float] = inputs.dist.uniform(low=2.0, high=5.0)
    on_hand: float = 80.0
    position: float = 80.0
    daily_demand: cb.Dataset
    daily_sales: cb.Dataset
    daily_stock: cb.Dataset
    daily_orders: cb.Dataset
    fill_rate: cb.Output[float]
    mean_stock: cb.Output[float]
    orders_per_week: cb.Output[float]

    @cb.process
    def trade(self):
        while True:
            cb.hold(1.0)
            demand = self.demand.next()
            sold = min(demand, self.on_hand)            # unmet demand is lost
            self.on_hand -= sold
            self.position -= sold                     # position = on hand + on order
            self.daily_demand.record(demand)
            self.daily_sales.record(sold)
            self.daily_stock.record(self.on_hand)
            quantity = self.policy.order_quantity(self.on_hand, self.position)
            if quantity > 0.0:
                cb.spawn(Delivery, store=self, quantity=quantity)
                self.position += quantity
                self.daily_orders.record(1.0)
            else:
                self.daily_orders.record(0.0)

    @cb.on_end
    def measure(self):
        self.fill_rate = self.daily_sales.sample_mean() / self.daily_demand.sample_mean()
        self.mean_stock = self.daily_stock.sample_mean()
        self.orders_per_week = 7.0 * self.daily_orders.sample_mean()


def policy_study() -> Store:
    """A store whose policy is swept: one design point per policy."""
    store = Store()
    store.policy = cb.sweep(  # pyright: ignore[reportAttributeAccessIssue]
        OrderUpTo(), MinMax(), FixedQuantity(), PeriodicReview())
    return store


def compare_policies(*, replications: int = 50, seed: int = 11):
    store = policy_study()
    results = cb.Experiment(
        store, replications=replications,
        window=cb.Window(warmup=30.0, duration=365.0), seed=seed,
    ).run()
    if results.failed.any():
        raise RuntimeError(f"{results.failed.sum()} policy trials failed")
    return store, results


def main(*, intervals=False) -> None:
    store, results = compare_policies()
    policies = results.levels(store.policy)       # the policy of each design point
    outcome = results[store]
    fill = outcome.fill_rate.mean()
    stock = outcome.mean_stock.mean()
    orders = outcome.orders_per_week.mean()
    print(f"{'policy':<15}{'fill rate':>10}{'mean stock':>12}{'orders/wk':>11}")
    for index, policy in enumerate(policies):
        print(f"{type(policy).__name__:<15}{fill[index]:>10.3f}"
              f"{stock[index]:>12.1f}{orders[index]:>11.2f}")
    for index in range(1, len(policies)):
        change = outcome.fill_rate.compare(a=0, b=index)
        precision = f"SE {change.standard_error:.4f}"
        if intervals:
            lower, upper = change.confidence_interval(.95)
            precision = f"95% CI {lower:+.4f} to {upper:+.4f}"
        print(f"fill rate, {type(policies[index]).__name__} - OrderUpTo: "
              f"{change.difference:+.4f} ({precision})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true", help="use SciPy for 95% confidence intervals")
    main(intervals=parser.parse_args().intervals)
