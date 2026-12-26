"""Periodic inventory routing. Run with python -m tutorial.albert_heijn."""

from itertools import combinations

import numpy as np

import cimba as cb
from tutorial.albert_heijn_data import DAILY, HOURS, PERIODS, XY, weeks
from tutorial.albert_heijn_paper import CAPACITY, main as paper_results

PREMIUM = 1.5
MAX_RESERVE = 3
GAP = 3
BUFFERS = (0, 0.5, 1, 1.5, 2)
Schedule = tuple[float, tuple[tuple[int, int], ...]]


def cycle(cost, gap):
    """Shortest repeating path. cost[t, d-1] prices a visit covering d periods."""
    periods = len(cost)
    best: Schedule = (float("inf"), ())
    for start in range(gap):
        paths: dict[int, Schedule] = {start: (0.0, ())}
        for end in range(start + 1, start + periods + 1):
            paths[end] = min(
                (paths[t][0] + cost[t % periods, end - t - 1],
                 paths[t][1] + ((t % periods, end - t),))
                for t in range(max(start, end - gap), end)
            )
        best = min(best, paths[start + periods])
    return best


def distance(group):
    """Closed tour. A two-stop route has equal length in either direction."""
    points = XY[[0, *(i + 1 for i in group), 0]]
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def volumes(history, group, start, duration):
    hours = np.arange(start * HOURS, (start + duration) * HOURS) % (PERIODS * HOURS)
    return history[:, hours][:, :, group].sum(axis=(1, 2))


def forecasts(history):
    """Estimate shipment means and deviations from whole historical weeks."""
    result = {}
    for size in (1, 2):
        for group in combinations(range(len(DAILY)), size):
            stats = np.empty((PERIODS, GAP, 2))
            for t, d in np.ndindex(PERIODS, GAP):
                sample = volumes(history, group, t, d + 1)
                stats[t, d] = sample.mean(), sample.std(ddof=1)
            result[group] = stats
    return result


def partitions(stores):
    if not stores:
        yield ()
        return
    first, *rest = stores
    for group in [(first,)] + [(first, i) for i in rest]:
        for tail in partitions([i for i in rest if i not in group]):
            yield (group,) + tail


def plan(stats, buffer, fixed=False, scenarios=None):
    """Choose one repeating timetable for each disjoint group of stores."""
    choices = {}
    for group, values in stats.items():
        required = values[:, :, 0] + buffer * values[:, :, 1]
        cost = np.where(required <= CAPACITY, distance(group), np.inf)
        if scenarios is not None:
            for t, d in np.ndindex(cost.shape):
                load = volumes(scenarios, group, t, d + 1)
                extra = np.maximum(0, (load - 1) // CAPACITY)
                cost[t, d] *= 1 + PREMIUM * extra.mean()
        if fixed:
            path = tuple((t, 2) for t in range(0, PERIODS, 2))
            choices[group] = (cost[::2, 1].sum(), path)
        else:
            choices[group] = cycle(cost, GAP)
    price, groups = min((sum(choices[g][0] for g in p), p)
                        for p in partitions(range(len(DAILY))))
    if not np.isfinite(price):
        raise ValueError("No feasible weekly timetable")
    return sorted((t, d, g) for g in groups for t, d in choices[g][1])


def continuation(routes, training):
    """Roll out the later dispatch decisions on historical weeks."""
    saved_length = np.zeros(len(training))
    threshold = np.zeros(PERIODS)
    for period in reversed(range(PERIODS)):
        threshold[period] = saved_length.mean()
        longest = np.zeros(len(training))
        for t, d, group in routes:
            if t == period:
                spill = volumes(training, group, t, d) > CAPACITY
                longest = np.maximum(longest, spill * distance(group))
        use = (longest > 0) & (longest >= threshold[period])
        saved_length[use] = longest[use]
    return threshold


class Distribution(cb.Model):
    count: cb.Param[int]
    reserve: cb.Param[int] = 1
    fee: cb.Param[float] = 0.0
    largest: cb.Array[float] = cb.Array(MAX_RESERVE)
    used: cb.Dataset = cb.Dataset()
    departures: cb.Input[int]
    orders: cb.Input[int]
    length: cb.Input[float]
    threshold: cb.Input[float]
    extra: cb.Dataset = cb.Dataset()
    cost: cb.Dataset = cb.Dataset()

    @cb.process
    def dispatch(self):
        for week in range(self.count):
            remaining = self.reserve
            extra = 0
            cost = self.fee * self.reserve
            for period in range(PERIODS):
                for i in range(self.reserve):
                    self.largest[i] = 0.0
                for route in range(self.departures.next()):
                    volume = self.orders.next()
                    additional = max(0, (volume - 1) // CAPACITY)
                    extra += additional
                    length = self.length.next()
                    cost += length * (1 + PREMIUM * additional)
                    # Keep the longest overflow trips at this departure.
                    for trip in range(min(additional, remaining)):
                        candidate = length
                        for i in range(remaining):
                            if candidate > self.largest[i]:
                                previous = self.largest[i]
                                self.largest[i] = candidate
                                candidate = previous
                # Marginal hurdles arrive in descending order of reserve count.
                spent = 0
                for credits in range(self.reserve, 0, -1):
                    hurdle = self.threshold.next()
                    if credits == remaining and self.largest[spent] > 0:
                        if self.largest[spent] >= hurdle:
                            cost -= (PREMIUM - 1) * self.largest[spent]
                            remaining -= 1
                            spent += 1
                cb.hold(float(HOURS))
            self.used.record(self.reserve - remaining)
            self.extra.record(extra)
            self.cost.record(cost)


def simulate(routes, history, hurdles, fee=0.0):
    """Reveal each actual store order only when the planned route departs."""
    depot = Distribution()
    depot.count = len(history)
    if hurdles.ndim != 2 or hurdles.shape[0] != PERIODS or hurdles.shape[1] > MAX_RESERVE:
        raise ValueError("Supply one row per slot and up to three standby credits")
    if np.any(np.diff(hurdles, axis=1) > 1e-8) or fee < 0:
        raise ValueError("Marginal hurdles must be nonincreasing and fees nonnegative")
    depot.reserve = hurdles.shape[1]
    depot.fee = float(fee)
    values = hurdles[:, ::-1].ravel() if depot.reserve else np.zeros(1)
    depot.threshold = cb.inputs.trace(np.tile(values, len(history)))
    ordered = sorted(routes)
    counts = np.bincount([t for t, _, _ in ordered], minlength=PERIODS)
    loads = np.column_stack([volumes(history, g, t, d) for t, d, g in ordered])
    depot.departures = cb.inputs.trace(np.tile(counts, len(history)))
    depot.orders = cb.inputs.trace(loads.ravel())
    depot.length = cb.inputs.trace(np.tile([distance(g) for _, _, g in ordered], len(history)))
    depot.used.capture()
    depot.extra.capture()
    depot.cost.capture()
    result = cb.Experiment(depot, seed=42).run(on_failure="raise")[depot]
    return (result.extra.trial(0, 0)[1], result.cost.trial(0, 0)[1],
            result.used.trial(0, 0)[1])


def replay(routes, history, threshold=None):
    """Baseline experiment with either zero or one prepaid standby trip."""
    hurdles = np.zeros((PERIODS, 0)) if threshold is None else threshold[:, None]
    extra, cost, _ = simulate(routes, history, hurdles)
    return extra, cost


def report(name, routes, history):
    extra, cost = replay(routes, history)
    base = sum(distance(g) for _, _, g in routes)
    print(f"{name:12} {len(routes):5} {base:8.1f} {extra.mean():7.2f} {cost.mean():9.1f}")
    return cost


def profile_check(joint, buffered, stochastic):
    """Freeze all plans before sampling three independent evaluation batches."""
    print("Profile    Joint  Buffered  Scenario    Difference +/- 95% half-width")
    for problem in (1, 2, 3):
        history = weeks(100 + problem, 3000, problem=problem)
        costs = [replay(r, history)[1] for r in (joint, buffered, stochastic)]
        delta = costs[2] - costs[1]
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        print(problem, np.mean(costs, axis=1).round(1), f"{delta.mean():.1f} +/- {half:.1f}")


def main():
    paper_results()
    training = weeks(10, 52)
    stats = forecasts(training)
    validation, test = weeks(11, 100), weeks(12, 500)
    for label, prediction in (("Flat", training.mean(axis=(0, 1))),
                              ("Hourly", training.mean(axis=0))):
        print(f"{label} test RMSE {np.sqrt(np.mean((test - prediction)**2)):.3f}")
    candidates = [plan(stats, z) for z in BUFFERS]
    print("Validation   trips     base   extra     total")
    costs = [report(f"z={z}", r, validation) for z, r in zip(BUFFERS, candidates)]
    winner = int(np.argmin(np.mean(costs, axis=1)))
    selected = candidates[winner]
    print("Selected", BUFFERS[winner], "routes (start, duration, store indices)")
    print(selected)
    policies = {"Fixed": plan(stats, 0, fixed=True), "Joint": candidates[0],
                "Buffered": selected}
    stochastic = plan(stats, 0, scenarios=training)
    print("Scenario routes", stochastic)
    hurdles = [np.full(PERIODS, x, dtype=float) for x in (0, 200, 400, 600)]
    for h in hurdles:
        h[-1] = 0
    validation_costs = [replay(selected, validation, h)[1].mean() for h in hurdles]
    print("Reserve validation", np.round(validation_costs, 2))
    tuned = hurdles[int(np.argmin(validation_costs))]
    ahead = continuation(selected, training)
    print("Lookahead thresholds", ahead.round(1))
    for name, history in (("Test", test), ("Stress", weeks(13, 500, 0.35))):
        print(f"{name:12} trips     base   extra     total")
        _, joint, buffered = [report(k, v, history) for k, v in policies.items()]
        risk = report("Scenario", stochastic, history)
        difference = risk - buffered
        width = 1.96 * difference.std(ddof=1) / np.sqrt(len(history))
        print(f"Scenario minus buffered {difference.mean():.1f} +/- {width:.1f}")
        for label, h in (("Greedy", hurdles[0]), ("CFA", tuned), ("DLA", ahead)):
            cost = replay(selected, history, h)[1]
            print(f"{label} cost {cost.mean():.2f}, savings vs hired {np.mean(buffered - cost):.2f}")
        delta = buffered - joint
        half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        print(f"Buffered minus joint {delta.mean():.1f} +/- {half:.1f}")

    profile_check(candidates[0], selected, stochastic)


if __name__ == "__main__":
    main()
