"""Periodic inventory routing. Run with python -m tutorial.albert_heijn."""

from itertools import combinations
from typing import NamedTuple

import numpy as np

import cimba as cb
from tutorial.albert_heijn_data import DAILY, HOURS, PERIODS, STORES, XY, slots, week, weeks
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


class Week(cb.Model):
    """One replication is one week. The timetable and dispatch rule are inputs."""

    reserve: cb.Param[int] = 0
    fee: cb.Param[float] = 0.0
    orders: cb.IndexedInput[int] = cb.IndexedInput(size=PERIODS * STORES)
    departures: cb.Input[int]
    first: cb.Input[int]
    second: cb.Input[int]
    span: cb.Input[int]
    length: cb.Input[float]
    threshold: cb.Input[float]
    largest: cb.Array[float] = cb.Array(MAX_RESERVE)
    cost: cb.Output[float]
    extra: cb.Output[float]
    used: cb.Output[float]

    @cb.process
    def dispatch(self):
        remaining = self.reserve
        extra = 0
        cost = self.fee * self.reserve
        for period in range(PERIODS):
            for i in range(self.reserve):
                self.largest[i] = 0.0
            for route in range(self.departures.next()):
                a, b = self.first.next(), self.second.next()
                span, length = self.span.next(), self.length.next()
                # The store's order covers every slot until the group's next visit.
                volume = 0
                for k in range(span):
                    slot = (period + k) % PERIODS
                    volume += self.orders[slot * STORES + a]
                    if b >= 0:
                        volume += self.orders[slot * STORES + b]
                additional = max(0, (volume - 1) // CAPACITY)
                extra += additional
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
        self.cost = cost
        self.extra = extra
        self.used = self.reserve - remaining


class Policy(NamedTuple):
    routes: list
    hurdles: np.ndarray = np.zeros((PERIODS, 0))
    fee: float = 0.0


def traces(policy):
    """The timetable and dispatch rule as six traces, replayed in every week."""
    routes, hurdles = sorted(policy.routes), policy.hurdles
    if hurdles.ndim != 2 or hurdles.shape[0] != PERIODS or hurdles.shape[1] > MAX_RESERVE:
        raise ValueError("Supply one row per slot and up to three standby credits")
    if np.any(np.diff(hurdles, axis=1) > 1e-8) or policy.fee < 0:
        raise ValueError("Marginal hurdles must be nonincreasing and fees nonnegative")
    counts = np.bincount([t for t, _, _ in routes], minlength=PERIODS)
    return dict(
        departures=cb.inputs.trace(counts),
        first=cb.inputs.trace([g[0] for _, _, g in routes]),
        second=cb.inputs.trace([g[1] if len(g) > 1 else -1 for _, _, g in routes]),
        span=cb.inputs.trace([d for _, d, _ in routes]),
        length=cb.inputs.trace([distance(g) for _, _, g in routes]),
        threshold=cb.inputs.trace(hurdles[:, ::-1].ravel() if hurdles.shape[1] else [0.0]),
    )


def orders(volatility=0.20, problem=1):
    """A fresh week of store orders in every replication."""
    def draw(rng, n):
        return week(rng, volatility, problem).ravel()
    return cb.inputs.generated(draw, metadata={"model": "albert_heijn_data.week",
                                               "volatility": volatility, "problem": problem})


def evaluate(policies, source, replications, seed):
    """Run every policy as a design point of one experiment on common weeks.

    Returns arrays of shape (policies, replications) for cost, extra trips and standby used.
    """
    depot = Week()
    columns = [traces(p) for p in policies]
    if len(policies) == 1:
        for field, value in columns[0].items():
            setattr(depot, field, value)
        depot.reserve = policies[0].hurdles.shape[1]
        depot.fee = float(policies[0].fee)
    else:
        names = list(columns[0])
        linked = cb.sweeps(*([c[n] for c in columns] for n in names),
                           [p.hurdles.shape[1] for p in policies],
                           [float(p.fee) for p in policies])
        for field, value in zip(names, linked):
            setattr(depot, field, value)
        depot.reserve, depot.fee = linked[-2], linked[-1]  # pyright: ignore[reportAttributeAccessIssue]
    depot.orders = source
    result = cb.Experiment(depot, replications=replications, seed=seed).run(
        on_failure="raise")[depot]
    return np.asarray(result.cost), np.asarray(result.extra), np.asarray(result.used)


def replay(routes, history, threshold=None):
    """Replay recorded hourly weeks exactly, one experiment per week."""
    hurdles = np.zeros((PERIODS, 0)) if threshold is None else np.asarray(threshold)[:, None]
    policy = Policy(routes, hurdles)
    extra, cost = [], []
    for observed in slots(history):
        c, e, _ = evaluate([policy], cb.inputs.trace(observed.ravel()), 1, 0)
        cost.append(c[0, 0])
        extra.append(e[0, 0])
    return np.array(extra), np.array(cost)


def paired(a, b):
    """Mean difference b - a and its 95% half-width."""
    delta = b - a
    return delta.mean(), 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))


VALIDATION, TEST = 1_000, 10_000


def main():
    paper_results()
    training = weeks(10, 52)
    stats = forecasts(training)

    # Planning: choose the buffer on validation weeks, then test four timetables once.
    candidates = [plan(stats, z) for z in BUFFERS]
    cost, extra, _ = evaluate([Policy(r) for r in candidates], orders(), VALIDATION, 11)
    print("Validation (buffer, planned trips, extra trips, weekly cost)")
    for z, r, c, e in zip(BUFFERS, candidates, cost, extra):
        print(f"  z={z:<4} {len(r):3} {e.mean():6.2f} {c.mean():9.1f}")
    selected = candidates[int(np.argmin(cost.mean(axis=1)))]
    plans = {"Fixed": plan(stats, 0, fixed=True), "Joint": candidates[0],
             "Buffered": selected, "Scenario": plan(stats, 0, scenarios=training)}
    cost, extra, _ = evaluate([Policy(r) for r in plans.values()], orders(), TEST, 12)
    print("Test (policy, planned trips, planned cost, extra trips, weekly cost)")
    for (name, r), c, e in zip(plans.items(), cost, extra):
        print(f"  {name:9} {len(r):3} {sum(distance(g) for *_, g in r):8.1f} {e.mean():6.2f} {c.mean():9.1f}")
    print("  Scenario minus buffered %.1f +/- %.1f" % paired(cost[2], cost[3]))
    for problem in (1, 2, 3):
        frozen = [Policy(plans[k]) for k in ("Joint", "Buffered", "Scenario")]
        cost, _, _ = evaluate(frozen, orders(problem=problem), TEST, 100 + problem)
        print(f"Profile {problem}", cost.mean(axis=1).round(1),
              "scenario minus buffered %.1f +/- %.1f" % paired(cost[1], cost[2]))

    # Dispatch on the buffered timetable: tune the threshold, then compare rules.
    hurdles = [np.full(PERIODS, x, dtype=float) for x in (0, 200, 400, 600)]
    for h in hurdles:
        h[-1] = 0
    cost, _, _ = evaluate([Policy(selected, h[:, None]) for h in hurdles], orders(), VALIDATION, 11)
    print("Threshold validation", cost.mean(axis=1).round(2))
    rules = {"Hire all": np.zeros((PERIODS, 0)), "Greedy": hurdles[0][:, None],
             "Threshold": hurdles[int(np.argmin(cost.mean(axis=1)))][:, None],
             "Rollout": continuation(selected, training)[:, None]}
    for label, source, seed in (("Test", orders(), 12), ("Stress", orders(0.35), 13)):
        cost, _, used = evaluate([Policy(selected, h) for h in rules.values()], source, TEST, seed)
        print(label, {k: round(float(c.mean()), 2) for k, c in zip(rules, cost)},
              "threshold minus greedy %.2f +/- %.2f" % paired(cost[1], cost[2]))


if __name__ == "__main__":
    main()
