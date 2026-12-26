"""Section 5 at full scale. Stagger every departure in 15-minute bins and size the fleet."""

from collections import defaultdict
from typing import NamedTuple

import numpy as np

from tutorial.albert_heijn_207 import PERIODS, metrics
from tutorial.albert_heijn_paper import CAPACITY

BIN = 15
# Assumed appointment slack. A wave's trucks may leave in its first two hours.
WINDOW = 8
# Assumed loading doors. At most this many trucks leave in one 15-minute bin.
DOCKS = 16
LEASE, BALANCE = 100.0, 1.0


class Trip(NamedTuple):
    slot: int
    visit: int
    position: int
    minutes: float
    load: float


class Depot(NamedTuple):
    fleet: int
    imbalance: float
    starts: tuple[int, ...]
    trucks: tuple[int, ...]
    profile: np.ndarray
    gap: float


def trips(net, visits, demand, handling):
    """One row per booked truck: wave, visit, row of metrics, full-load minutes, planned load."""
    rows = []
    for index, (t, d, group, counts) in enumerate(visits):
        minutes = metrics(net[0], group, t)[:, 1] + CAPACITY * handling
        mean = demand[t, d][:, group].mean(axis=0)
        direct = np.minimum(mean, CAPACITY * np.array(counts[:-1]))
        loads = [*direct, mean.sum() - direct.sum()]
        for pos, count in enumerate(counts):
            rows.extend(Trip(t, index, pos, float(minutes[pos]), loads[pos] / count)
                        for _ in range(count))
    return rows


def clock(slot, start):
    """Minutes after the day's morning wave opens. The afternoon wave opens 6 hours later."""
    return 360 * (slot % 2) + BIN * start


def calendar(jobs, starts):
    """Reuse the first returned truck, in departure order. Exact for identical vehicles."""
    trucks = [0] * len(jobs)
    fleet = 0
    for day in range(PERIODS // 2):
        today = [j for j, job in enumerate(jobs) if job.slot // 2 == day]
        today.sort(key=lambda j: (clock(jobs[j].slot, starts[j]), j))
        returns: list[float] = []
        for j in today:
            leave = clock(jobs[j].slot, starts[j])
            back = leave + jobs[j].minutes
            if back > 1440:
                raise ValueError("Trip runs into the next day's morning wave")
            free = [i for i, r in enumerate(returns) if r <= leave]
            if free:
                truck = min(free, key=returns.__getitem__)
                returns[truck] = back
            else:
                truck = len(returns)
                returns.append(back)
            trucks[j] = truck
        fleet = max(fleet, len(returns))
    return fleet, tuple(trucks)


def profile(jobs, starts):
    loads = np.zeros((PERIODS, WINDOW))
    for job, start in zip(jobs, starts):
        loads[job.slot, start] += job.load
    return loads


def imbalance(loads):
    """Absolute container deviation from the weekly mean over all 96 loading bins."""
    return float(abs(loads - loads.mean()).sum())


def schedule(jobs, time_limit=3600.0):
    """Choose a start bin for every truck. Minimize lease cost plus loading imbalance.

    The solve stops at a 0.1% relative gap. The time limit is only a safety net: hitting
    it raises, so results never depend on machine speed.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix

    # Identical trucks from one visit row are interchangeable; schedule them as counts.
    kinds = defaultdict(list)
    for j, job in enumerate(jobs):
        kinds[job.slot, job.visit, job.position].append(j)
    keys = list(kinds)
    n = len(keys) * WINDOW
    fleet, devs = n, n + 1
    size = devs + PERIODS * WINDOW
    target = sum(job.load for job in jobs) / (PERIODS * WINDOW)
    rows, cols, vals, lower, upper = [], [], [], [], []

    def add(entries, lo, hi):
        r = len(lower)
        for c, v in entries:
            rows.append(r)
            cols.append(c)
            vals.append(v)
        lower.append(lo)
        upper.append(hi)

    for k, key in enumerate(keys):
        add([(k * WINDOW + b, 1.0) for b in range(WINDOW)], len(kinds[key]), len(kinds[key]))
    for t in range(PERIODS):
        members = [k for k, key in enumerate(keys) if key[0] == t]
        for b in range(WINDOW):
            add([(k * WINDOW + b, 1.0) for k in members], 0, DOCKS)
            load = [(k * WINDOW + b, jobs[kinds[keys[k]][0]].load) for k in members]
            dev = devs + t * WINDOW + b
            add(load + [(dev, -1.0)], -np.inf, target)
            add(load + [(dev, 1.0)], target, np.inf)
    # Peak use occurs at a departure. Check every departure time of each day.
    for day in range(PERIODS // 2):
        members = [k for k, key in enumerate(keys) if key[0] // 2 == day]
        for wave in (2 * day, 2 * day + 1):
            for b in range(WINDOW):
                now = clock(wave, b)
                busy = []
                for k in members:
                    job = jobs[kinds[keys[k]][0]]
                    busy.extend((k * WINDOW + s, 1.0) for s in range(WINDOW)
                                if clock(job.slot, s) <= now < clock(job.slot, s) + job.minutes)
                if busy:
                    add(busy + [(fleet, -1.0)], -np.inf, 0)
    matrix = coo_matrix((vals, (rows, cols)), shape=(len(lower), size)).tocsc()
    cost = np.r_[np.zeros(n), LEASE, np.full(PERIODS * WINDOW, BALANCE)]
    result = milp(cost, integrality=np.r_[np.ones(n + 1), np.zeros(PERIODS * WINDOW)],
                  bounds=Bounds(0, np.inf),
                  constraints=LinearConstraint(matrix, lower, upper),  # pyright: ignore[reportArgumentType]
                  options={"time_limit": time_limit, "mip_rel_gap": 0.001})
    if result.status != 0 or result.x is None:
        raise RuntimeError(f"No proven depot schedule: {result.message}")
    counts = np.rint(result.x[:n]).astype(int).reshape(len(keys), WINDOW)
    starts = [0] * len(jobs)
    for k, key in enumerate(keys):
        bins = np.repeat(np.arange(WINDOW), counts[k])
        for j, b in zip(kinds[key], bins):
            starts[j] = int(b)
    used, trucks = calendar(jobs, starts)
    loads = profile(jobs, starts)
    bound = getattr(result, "mip_dual_bound", None)
    gap = 0.0 if bound is None else float((result.fun - bound) / max(abs(result.fun), 1e-9))
    return Depot(used, imbalance(loads), tuple(starts), trucks, loads, gap)


def simultaneous(jobs):
    """The weekly model's convention: every truck leaves at the opening of its wave."""
    starts = [0] * len(jobs)
    used, trucks = calendar(jobs, starts)
    loads = profile(jobs, starts)
    return Depot(used, imbalance(loads), tuple(starts), trucks, loads, 0.0)


def lower_bound(jobs):
    """No schedule beats an even spread inside every wave. If no truck can leave twice
    within one window, none beats the busiest wave either."""
    waves = np.zeros(PERIODS)
    count = np.zeros(PERIODS)
    for job in jobs:
        waves[job.slot] += job.load
        count[job.slot] += 1
    even = np.repeat(waves / WINDOW, WINDOW)
    once = min(job.minutes for job in jobs) > BIN * (WINDOW - 1)
    return int(count.max()) if once else 1, float(abs(even - even.mean()).sum())

