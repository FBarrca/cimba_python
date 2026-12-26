"""207 synthetic stores. Run with python -m tutorial.albert_heijn_207 --export results.csv."""

import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from tutorial.albert_heijn import GAP, PERIODS, PREMIUM, cycle
from tutorial.albert_heijn_mixed import Visit, book, cover_details, dispatch_traces
from tutorial.albert_heijn_paper import CAPACITY, COST, KM, MINUTES, ROUTES_E, STORES, historical_cost
from tutorial.albert_heijn_reconstruction import panels

RADII = {"compact": 45, "regional": 65, "wide": 85}
POLICIES = ("fixed", "joint", "buffer", "scenario")
RATES = (0.60, 50.0)
REPS = 100


def geography(radius):
    rng = np.random.default_rng(550 + radius)
    angle = rng.uniform(0, 2 * np.pi, STORES)
    xy = radius * np.sqrt(rng.random(STORES))[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    # Synthetic road distance includes a detour factor and depot at the origin.
    nodes = np.vstack((xy, [0, 0]))
    km = 1.2 * np.linalg.norm(nodes[:, None] - nodes[None, :], axis=2)
    open_pm = np.random.default_rng(552).random(STORES) < 0.8
    groups: set[tuple[int, ...]] = {(i,) for i in range(STORES)}
    for i, row in enumerate(km[:-1, :-1]):
        for j in np.argsort(row)[1:5]:
            groups.add(tuple(sorted((i, int(j)))))
    return km, open_pm, sorted(groups)


def hourly(week):
    """Split integer hundredths into 12 hours without changing a daily total."""
    weights = np.array([6, 8, 9, 10, 9, 8, 6, 5, 6, 8, 12, 13])
    # Vary morning share by store, retaining the relative shape within each half.
    am = np.random.default_rng(551).uniform(0.40, 0.60, STORES)
    fractions = weights[:, None] * np.vstack((np.tile(am, (6, 1)), np.tile(1-am, (6, 1)))) / 50
    cumulative = np.rint(week[:, None] * fractions.cumsum(axis=0)).astype(int)
    return np.diff(cumulative, axis=1, prepend=0)


def samples(week, seed, training):
    """100 weeks of orders. Training totals across weeks equal the forecast in hundredths."""
    rng = np.random.default_rng(seed)
    mean = hourly(week).reshape(PERIODS, 6, STORES).sum(axis=1)
    shock = rng.lognormal(-0.02, 0.2, (6, REPS))
    if training:
        draws = np.empty((REPS, PERIODS, STORES), dtype=np.int64)
        for t in range(PERIODS):
            p = shock[t // 2] / shock[t // 2].sum()
            draws[:, t] = rng.multinomial(mean[t], p).T
        return draws
    return rng.poisson(mean[None] / 100 * shock.T.repeat(2, axis=1)[:, :, None])


def intervals(draws):
    return {(t, d): draws[:, (t + np.arange(d)) % PERIODS].sum(axis=1)
            for t in range(PERIODS) for d in range(1, GAP + 1)}


def metrics(km, group, slot):
    """Rows are direct trips then one shared tour. Columns are km, minutes and cost."""
    direct = [2 * km[i, -1] for i in group]
    shared = km[-1, group[0]] + km[group[0], group[-1]] + km[group[-1], -1]
    if len(group) > 2:
        shared = min(km[-1, order[0]] + sum(km[i, j] for i, j in zip(order, order[1:]))
                     + km[order[-1], -1] for order in permutations(group))
    lengths = np.array([*direct, shared])
    minutes = 60 * lengths / (50 if slot % 2 == 0 else 42) + 35 + 20 * np.array([1]*len(group) + [len(group)])
    return np.column_stack((lengths, minutes, historical_cost(lengths, minutes, RATES)))


@njit
def arc(rows, rates):
    mean_cost, normal = book(rows, rates, False)
    risk_cost, risk = book(rows, rates, True)
    # Reserve half a standard deviation at each store, to the nearest hundredth.
    safe = rows.copy()
    for i in range(rows.shape[1]):
        safe[0, i] += round(0.5 * len(rows) * rows[:, i].std())
    buffer_cost, buffer = book(safe, rates, False)
    return (mean_cost, buffer_cost, risk_cost), (normal, buffer, risk)


def choose_groups(groups, scores):
    """Binary set partition with one equality constraint for every store."""
    incidence = np.zeros((STORES, len(groups)))
    for i, group in enumerate(groups):
        incidence[list(group), i] = 1
    result = milp(scores, integrality=1, bounds=Bounds(0, 1),
                  constraints=LinearConstraint(csc_matrix(incidence), 1, 1),
                  options={"mip_rel_gap": 0.0})
    if not result.success:
        raise RuntimeError(result.message)
    return np.flatnonzero(result.x > 0.5)


def schedule_options(network, demand, policies=POLICIES):
    km, pm, groups = network
    choices = {policy: [] for policy in policies}
    for group in groups:
        costs = np.full((3, PERIODS, GAP), np.inf)
        trucks = {}
        for t in range(PERIODS):
            if t % 2 and not all(pm[i] for i in group):
                continue
            rates = metrics(km, group, t)[:, 2].copy()
            for d in range(1, GAP + 1):
                rows = demand[t, d][:, group]
                if policies == ("joint",):
                    costs[0, t, d-1], booking = book(rows, rates, False)
                    trucks[t, d] = (booking,)
                else:
                    prices, trucks[t, d] = arc(rows, rates)
                    costs[:, t, d-1] = prices
        for policy, idx in zip(POLICIES, (0, 0, 1, 2)):
            if policy not in choices:
                continue
            if policy == "fixed":
                path = tuple((t, 2) for t in range(0, PERIODS, 2))
                price = costs[0, ::2, 1].sum()
            else:
                price, path = cycle(costs[idx], GAP)
            visits = [Visit(t, d, group, tuple(map(int, trucks[t, d][idx]))) for t, d in path]
            choices[policy].append((price, visits))
    return choices


def schedules(network, demand, policies=POLICIES):
    groups = network[2]
    for policy, options in schedule_options(network, demand, policies).items():
        indices = choose_groups(groups, [v[0] for v in options])
        yield policy, sorted(v for i in indices for v in options[i][1])


def audit(network, visits, demand):
    """Check planned capacity, each appointment, and cyclic coverage."""
    _, pm, groups = network
    allowed = set(groups)
    coverage = np.zeros((PERIODS, len(pm)), dtype=int)
    assignment = {}
    for t, d, g, counts in visits:
        if g not in allowed or not 1 <= d <= GAP or not 0 <= t < PERIODS:
            raise ValueError("Invalid group or interval")
        if t % 2 and not all(pm[i] for i in g):
            raise ValueError("Closed afternoon window")
        if any(assignment.setdefault(i, g) != g for i in g):
            raise ValueError("Store changed groups")
        coverage[np.ix_((t + np.arange(d)) % PERIODS, g)] += 1
        mean = demand[t, d][:, g].mean(axis=0)
        if min(counts) < 0 or np.maximum(0, mean - CAPACITY * np.array(counts[:-1])).sum() > CAPACITY * counts[-1] + 1e-8:
            raise ValueError("Insufficient booked capacity")
    if not np.all(coverage == 1):
        raise ValueError("Every store-slot must be covered exactly once")


@njit
def overflow(rows, rates, counts):
    bills = np.empty(len(rows))
    offers = np.empty(len(rows))
    for j in range(len(rows)):
        residual = np.maximum(0, rows[j] - CAPACITY * counts[:-1])
        bills[j], offers[j] = cover_details(residual, rates, counts[-1] * CAPACITY)
    return bills, offers


def opportunities(network, visits, orders):
    """Keep the highest-priced hired trip at each decision time."""
    best = np.zeros((REPS, PERIODS))
    cost = np.zeros(REPS)
    for t, d, g, counts in visits:
        rates = metrics(network[0], g, t)[:, 2].copy()
        hired, offer = overflow(orders[t, d][:, g], rates, np.array(counts))
        cost += counts @ rates + PREMIUM * hired
        best[:, t] = np.maximum(best[:, t], offer)
    return cost, best


def reserve_saving(offers, hurdles):
    available = np.ones(len(offers), dtype=bool)
    savings = np.zeros(len(offers))
    for t, hurdle in enumerate(hurdles):
        take = available & (offers[:, t] > 0) & (offers[:, t] >= hurdle)
        savings[take] = (PREMIUM - 1) * offers[take, t]
        available[take] = False
    return savings


def dispatch_rules(train, validation):
    """One standby credit. Each rule uses only the current wave and past data."""
    later = np.zeros(len(train))
    rollout = np.zeros(PERIODS)
    value = np.zeros(PERIODS)
    future = 0.0
    for t in reversed(range(PERIODS)):
        rollout[t] = later.mean()
        value[t] = future
        later = np.where(train[:, t] >= rollout[t], train[:, t], later)
        future = np.maximum(train[:, t], future).mean()
    grid = [np.full(PERIODS, x, dtype=float) for x in (0, 100, 200, 300, 400, 500)]
    for h in grid:
        h[-1] = 0
    tuned = max(grid, key=lambda h: reserve_saving(validation, h).mean())
    return {"greedy": grid[0], "cfa": tuned, "dla": rollout, "vfa": value}


def assess(network, visits, test):
    km, _, _ = network
    totals = np.zeros(3)
    rates, loads = [], []
    for t, d, g, counts in visits:
        measures = metrics(km, g, t)
        totals += counts @ measures
        rates.append(measures[:, 2])
        loads.append(test[t, d][:, g])
    weekly = dispatch_traces(visits, rates, loads)
    return totals, weekly


def experiment():
    networks = {key: geography(radius) for key, radius in RADII.items()}
    for name, panel in panels().items():
        for p, week in enumerate(panel):
            train = intervals(samples(week, 800+p, True))
            test = intervals(samples(week, 900+p, False))
            validation = intervals(samples(week, 1000+p, False))
            for label, network in networks.items():
                results = {}
                for policy, visits in schedules(network, train):
                    audit(network, visits, train)
                    totals, costs = assess(network, visits, test)
                    results[policy] = visits, totals, costs
                for policy, (visits, (km, minutes, planned), costs) in results.items():
                    delta = costs - results["fixed"][2]
                    vs_joint = costs - results["joint"][2]
                    check, offers = opportunities(network, visits, test)
                    np.testing.assert_allclose(costs, check, rtol=1e-10)
                    rules = dispatch_rules(opportunities(network, visits, train)[1],
                                           opportunities(network, visits, validation)[1])
                    savings = {k: reserve_saving(offers, v).mean() for k, v in rules.items()}
                    yield dict(panel=name, problem=p+1, network=label, policy=policy,
                               trips=sum(sum(v.trucks) for v in visits), km=km, minutes=minutes,
                               planned=planned, simulated=costs.mean(), vs_fixed=delta.mean(),
                               half_width=1.96 * delta.std(ddof=1) / np.sqrt(REPS),
                               vs_joint=vs_joint.mean(),
                               joint_half_width=1.96 * vs_joint.std(ddof=1) / np.sqrt(REPS),
                               **savings, paper_E_trips=ROUTES_E[p], paper_E_km=KM[p, 4],
                               paper_E_minutes=MINUTES[p, 4], paper_E_cost=COST[p, 4])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    rows = list(experiment())
    if args.export:
        with args.export.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(float(v), 3) if isinstance(v, float) else v for k, v in row.items()})
    for network in RADII:
        for policy in POLICIES:
            group = [r for r in rows if r["network"] == network and r["policy"] == policy]
            print(network, policy, *(round(float(np.mean([float(r[k]) for r in group])), 1)
                  for k in ("trips", "km", "minutes", "planned", "simulated", "vs_fixed")))


if __name__ == "__main__":
    main()
