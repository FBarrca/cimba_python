"""Section 3 lab. Jointly choose clusters, visits and direct/shared truck bookings."""

from functools import lru_cache
from itertools import combinations, permutations
from typing import NamedTuple

import numpy as np
from numba import njit

import cimba as cb
from cimba import Experiment  # Register model operations before the first Numba fit.
from tutorial.albert_heijn import CAPACITY, GAP, PERIODS, PREMIUM, cycle, distance, volumes
from tutorial.albert_heijn_data import DAILY, HOURS, weeks


@njit
def cover_details(load, prices, shared_capacity):
    """Minimum extra cost after using the committed direct trucks first.

    Enumerate direct trip counts. The last price is for a tour of the whole
    group. Its residual requirement fixes the minimum number of shared trips.
    """
    n = len(load)
    options = 1
    for quantity in load:
        options *= 1 + (quantity + CAPACITY - 1) // CAPACITY
    best = np.inf
    longest = 0.0
    for code in range(options):
        offer = 0.0
        remaining = -shared_capacity
        cost = 0.0
        for i in range(n):
            radix = 1 + (load[i] + CAPACITY - 1) // CAPACITY
            count = code % radix
            code //= radix
            remaining += max(0, load[i] - count * CAPACITY)
            cost += count * prices[i]
            if count:
                offer = max(offer, prices[i])
        shared = max(0, (remaining + CAPACITY - 1) // CAPACITY)
        cost += shared * prices[n]
        if cost < best:
            best = cost
            longest = max(offer, prices[n]) if shared else offer
    return best, longest


@njit
def cover(load, prices, shared_capacity):
    return cover_details(load, prices, shared_capacity)[0]


@njit
def exceptions(orders, prices, booked):
    """Optimize hired routes using only the orders at this departure."""
    costs = np.empty(len(orders))
    for j in range(len(orders)):
        residual = np.maximum(0, orders[j] - CAPACITY * booked[:-1])
        costs[j] = PREMIUM * cover(residual, prices, CAPACITY * booked[-1])
    return costs


@njit
def book(orders, prices, risk):
    """Exact mean-feasible booking, optionally pricing recourse on training weeks."""
    samples, n = orders.shape
    totals = orders.sum(axis=0)
    largest = np.zeros(n, dtype=np.int64)
    for row in orders:
        largest = np.maximum(largest, row)
    limits = (largest + CAPACITY - 1) // CAPACITY
    # A shared singleton is the same trip as a direct singleton.
    if n == 1:
        limits[0] = 0
    best = np.inf
    choice = np.zeros(n + 1, dtype=np.int64)
    trips = choice.copy()
    for code in range(np.prod(limits + 1)):
        demand = 0
        peak = 0
        direct = 0.0
        for i in range(n):
            trips[i] = code % (limits[i] + 1)
            code //= limits[i] + 1
            demand += max(0, totals[i] - samples * CAPACITY * trips[i])
            peak += max(0, largest[i] - CAPACITY * trips[i])
            direct += trips[i] * prices[i]
        minimum = (demand + samples * CAPACITY - 1) // (samples * CAPACITY)
        maximum = (peak + CAPACITY - 1) // CAPACITY if risk else minimum
        for count in range(minimum, maximum + 1):
            score = direct + count * prices[n]
            if score >= best:
                break
            trips[n] = count
            if risk:
                score += exceptions(orders, prices, trips).mean()
            if score < best:
                best = score
                choice = trips.copy()
    return best, choice


class Visit(NamedTuple):
    start: int
    duration: int
    stores: tuple[int, ...]
    trucks: tuple[int, ...]  # direct counts in store order, then shared count


@lru_cache(None)
def prices(group):
    direct = [distance((i,)) for i in group]
    return np.array([*direct, min(distance(order) for order in permutations(group))])


def orders_for(history, group, t, d):
    return np.column_stack([volumes(history, (i,), t, d) for i in group])


def optimize(history, limit=5, fixed=False, risk=False):
    """Price all clusters, then solve the set partition exactly on five stores."""
    stores = tuple(range(len(DAILY)))
    if not 1 <= limit <= len(stores):
        raise ValueError("Invalid group size")
    orders = {(t, d): orders_for(history, stores, t, d)
              for t in range(PERIODS) for d in range(1, GAP + 1)
              if not fixed or (t % 2 == 0 and d == 2)}
    groups = {}
    for size in range(1, limit + 1):
        for group in combinations(stores, size):
            costs = np.full((PERIODS, GAP), np.inf)
            visits = {}
            for (t, d), rows in orders.items():
                price, trips = book(rows[:, group], prices(group), risk)
                costs[t, d - 1] = price
                visits[t, d] = Visit(t, d, group, tuple(map(int, trips)))
            score, path = cycle(costs, GAP)
            groups[group] = score, tuple(visits[key] for key in path)

    @lru_cache(None)
    def partition(left):
        if not left:
            return 0.0, ()
        choices = []
        for group, (score, visits) in groups.items():
            if group[0] == left[0] and set(group).issubset(left):
                rest, tail = partition(tuple(i for i in left if i not in group))
                choices.append((score + rest, visits + tail))
        return min(choices)

    return partition(stores)


def evaluate(visits, history):
    """Weekly costs with all planned trips paid, including idle capacity."""
    regular = 0.0
    hired = np.zeros(len(history))
    for t, d, group, counts in visits:
        rates = prices(group)
        regular += rates @ counts
        hired += exceptions(orders_for(history, group, t, d), rates, np.array(counts))
    return regular, hired


class MixedDispatch(cb.Model):
    """Reveal each store order at the start of its coverage interval."""

    count: cb.Param[int]
    waves: cb.Input[int]
    group_size: cb.Input[int]
    orders: cb.Input[int]
    trucks: cb.Input[int]
    rate: cb.Input[float]
    total: cb.Dataset = cb.Dataset()

    @cb.process
    def dispatch(self):
        for week in range(self.count):
            bill = 0.0
            for slot in range(PERIODS):
                for group in range(self.waves.next()):
                    n = self.group_size.next()
                    residual = np.empty(n, dtype=np.int64)
                    rates = np.empty(n + 1, dtype=np.float64)
                    for i in range(n):
                        direct = self.trucks.next()
                        rates[i] = self.rate.next()
                        bill += direct * rates[i]
                        residual[i] = max(0, self.orders.next() - direct * CAPACITY)
                    shared = self.trucks.next()
                    rates[n] = self.rate.next()
                    bill += shared * rates[n]
                    bill += PREMIUM * cover(residual, rates, shared * CAPACITY)
                cb.hold(float(HOURS))
            self.total.record(bill)


def replay(visits, history):
    """Execute the chosen schedule with independent weekly order scenarios."""
    visits = sorted(visits)
    rates = [prices(v.stores) for v in visits]
    loads = [orders_for(history, v.stores, v.start, v.duration) for v in visits]
    return dispatch_traces(visits, rates, loads)


def dispatch_traces(visits, rates, loads):
    """Run chronological bookings with aligned route rates and store order matrices."""
    depot = MixedDispatch()
    depot.count = len(loads[0])
    counts = np.bincount([v.start for v in visits], minlength=PERIODS)
    depot.waves = cb.inputs.trace(np.tile(counts, depot.count))
    depot.group_size = cb.inputs.trace(np.tile([len(v.stores) for v in visits], depot.count))
    depot.trucks = cb.inputs.trace(np.tile(np.concatenate([v.trucks for v in visits]), depot.count))
    depot.rate = cb.inputs.trace(np.tile(np.concatenate(rates), depot.count))
    depot.orders = cb.inputs.trace(np.column_stack(loads).ravel())
    depot.total.capture()
    result = Experiment(depot, seed=42).run(on_failure="raise")[depot]
    return result.total.trial(0, 0)[1]


def refit():
    """Assess sensitivity to ten alternative training samples on one common test."""
    test = weeks(310, 1000)
    differences = []
    for seed in range(300, 310):
        train = weeks(seed, 52)
        baseline = replay(optimize(train)[1], test)
        candidate = replay(optimize(train, risk=True)[1], test)
        differences.append((candidate - baseline).mean())
    return np.array(differences)


def main():
    train = weeks(10, 52)
    plans = {}
    print("Fixed times or flexible, cluster limit, cost criterion, planned, trips")
    for fixed, limit, risk in [(True, 2, False), (True, 5, False), (False, 2, False),
                               (False, 5, False), (False, 5, True)]:
        score, visits = optimize(train, limit, fixed, risk)
        regular, _ = evaluate(visits, train)
        print(fixed, limit, round(score, 2), round(regular, 2), sum(sum(v.trucks) for v in visits))
        plans[fixed, limit, risk] = visits
    for problem in (1, 2, 3):
        test = weeks(200 + problem, 3000, problem=problem)
        costs = []
        for visits in plans.values():
            costs.append(replay(visits, test))
        change = costs[-1] - costs[-2]
        half = 1.96 * change.std(ddof=1) / np.sqrt(len(change))
        print(problem, np.mean(costs, axis=1).round(2), f"{change.mean():+.2f} +/- {half:.2f}")

    print("Refit differences", refit().round(1))


if __name__ == "__main__":
    main()
