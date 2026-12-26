"""Section 5 lab. Assign Monday routes and balance depot loading in 15-minute bins."""

from itertools import product

import numpy as np

from tutorial.albert_heijn import forecasts, plan, weeks

# For model stores 1 through 4, including loading, travel, service and return.
DURATION = (8, 2, 5, 7)
TARGET = (10, 10, 10, 10, 10, 10)
LIMIT = 30


def monday():
    """Rounded planned containers in the first departure wave of the scenario plan."""
    train = weeks(10, 52)
    stats = forecasts(train)
    routes = plan(stats, 0, scenarios=train)
    wave = {g: int(np.rint(stats[g][t, d - 1, 0])) for t, d, g in routes if t == 1}
    if set(wave) != {(1,), (2,), (3,), (4,)}:
        raise ValueError("The teaching shift requires four specified Monday routes")
    return tuple(wave[i,] for i in range(1, 5))


def assign(starts):
    """Reuse the earliest returning truck, or lease another if all are busy."""
    returns = []
    trucks = [0] * len(starts)
    for job in sorted(range(len(starts)), key=starts.__getitem__):
        truck = min(range(len(returns)), key=returns.__getitem__, default=None)
        if truck is None or returns[truck] > starts[job]:
            truck = len(returns)
            returns.append(0)
        trucks[job] = truck
        returns[truck] = starts[job] + DURATION[job]
    return tuple(trucks)


def solve(loads, flex, weight):
    """Return objective, leases, absolute workload deviation, starts, trucks and bins."""
    best = None
    for starts in product(range(flex + 1), repeat=len(loads)):
        bins = [0] * len(TARGET)
        for t, load in zip(starts, loads):
            bins[t] += load
        if max(bins) > LIMIT:
            continue
        trucks = assign(starts)
        leases = len(set(trucks))
        deviation = sum(abs(actual - target) for actual, target in zip(bins, TARGET))
        row = (100 * leases + weight * deviation, leases, deviation, starts, trucks, tuple(bins))
        if best is None or row[0] < best[0]:
            best = row
    if best is None:
        raise ValueError("No starts respect the depot loading limit")
    return best


if __name__ == "__main__":
    loads = monday()
    print("Planned loads", loads)
    for flex, weight in ((1, 0), (5, 0), (5, 1)):
        print(f"Latest bin {flex}, weight {weight}", solve(loads, flex, weight))
