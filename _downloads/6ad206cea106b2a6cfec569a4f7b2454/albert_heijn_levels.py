"""Choose a timetable, reserve contract and dispatch policy on the same weeks."""

from itertools import product

import numpy as np

from tutorial.albert_heijn import (
    BUFFERS, CAPACITY, MAX_RESERVE, PERIODS, distance, forecasts, plan, simulate,
    volumes, weeks,
)

FEE = 120.0  # assumed weekly cost per reserved trip, paid even when unused


def shipment(first, second, loads):
    """Cheapest mix of direct and shared trucks for two known store loads."""
    if first == second or len(loads) != 2 or min(loads) < 0:
        raise ValueError("Expected two distinct stores and two nonnegative volumes")
    a, b = loads
    candidates = []
    for direct_a, direct_b in product(range(int(np.ceil(a / CAPACITY)) + 1),
                                      range(int(np.ceil(b / CAPACITY)) + 1)):
        residual = max(0, a - direct_a * CAPACITY) + max(0, b - direct_b * CAPACITY)
        shared = int(np.ceil(residual / CAPACITY))
        cost = (direct_a * distance((first,)) + direct_b * distance((second,))
                + shared * distance((first, second)))
        candidates.append((cost, direct_a, direct_b, shared))
    return min(candidates)


def marginal_values(routes, training):
    """Approximate the future value of each extra credit in tour-length units."""
    future = np.zeros(MAX_RESERVE)
    hurdles = np.zeros((PERIODS, MAX_RESERVE))
    for slot in reversed(range(PERIODS)):
        hurdles[slot] = future
        # A credit either covers a current trip or keeps its future value.
        offers = [np.broadcast_to(future, (len(training), MAX_RESERVE))]
        for t, d, group in routes:
            if t == slot:
                orders = volumes(training, group, t, d)
                trips = np.maximum(0, (orders - 1) // CAPACITY)
                offers.append(distance(group) * (trips[:, None] > np.arange(MAX_RESERVE)))
        ordered = np.sort(np.column_stack(offers), axis=1)
        future = ordered[:, -MAX_RESERVE:][:, ::-1].mean(axis=0)
    return hurdles


def menu(training, validation):
    """Validation costs before reservation fees for every candidate package."""
    stats = forecasts(training)
    schedules = {"Fixed": plan(stats, 0, fixed=True),
                 **{f"z={z}": plan(stats, z) for z in BUFFERS},
                 "Scenario": plan(stats, 0, scenarios=training)}
    options = {}
    for name, routes in schedules.items():
        value = marginal_values(routes, training)
        for rule, table in (("Greedy", np.zeros_like(value)), ("VFA", value)):
            for k in range(MAX_RESERVE + 1):
                if not k and rule == "VFA":
                    continue
                hurdles = table[:, :k]
                _, costs, _ = simulate(routes, validation, hurdles)
                options[name, k, rule] = (costs.mean(), routes, hurdles)
    return options


def choose(options, fee):
    """Charge the reservation once per week, independently of actual usage."""
    return min(options, key=lambda key: options[key][0] + fee * key[1])


def main():
    print("Trip mix (cost, direct to 0, direct to 3, shared)")
    for loads in ((14, 10), (18, 12), (28, 12)):
        print(loads, shipment(0, 3, loads))
    options = menu(weeks(10, 52), weeks(11, 100))
    for fee in (0, 60, FEE, 180, 300):
        key = choose(options, fee)
        print(f"Fee {fee}: {key}, validation {options[key][0] + fee * key[1]:.2f}")
    best = choose(options, FEE)
    no_contract = min((k for k in options if k[1] == 0), key=lambda k: options[k][0])
    test = weeks(21, 3000)
    _, base_routes, base_hurdles = options[no_contract]
    baseline = simulate(base_routes, test, base_hurdles)[1]
    print("Frozen package, mean used, weekly cost, change from no contract, 95% half-width")
    for key in options:
        if key[0] != best[0] and key != no_contract:
            continue
        _, routes, hurdles = options[key]
        _, cost, used = simulate(routes, test, hurdles, FEE)
        delta = cost - baseline
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(test))
        print(key, f"{used.mean():.2f} {cost.mean():.2f} {delta.mean():+.2f} +/- {half:.2f}")


if __name__ == "__main__":
    main()
