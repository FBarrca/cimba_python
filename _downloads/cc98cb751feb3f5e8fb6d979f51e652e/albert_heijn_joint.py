"""Joint planning on the frozen 207-store calibration, with 15-minute depot timing and CVaR."""

import argparse
import csv
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

from tutorial.albert_heijn_207 import (
    PERIODS, REPS, PREMIUM, RATES, assess, audit, intervals, metrics, opportunities, panels,
    samples, schedules,
)
from tutorial.albert_heijn_calibration import calibrate, network
from tutorial.albert_heijn_depot import BALANCE, DOCKS, LEASE, WINDOW, schedule, simultaneous, trips
from tutorial.albert_heijn_paper import CAPACITY, COST, historical_cost

FEE = 120.0
# Risk preference: J = (1 - RISK) * mean + RISK * CVaR at level ALPHA (worst 10% of weeks).
ALPHA, RISK = 0.9, 0.5
# Planned transport may exceed the optimizer's own cheapest plan by at most this share.
BUDGET = 0.001
# Pairs from the nearest 15 stores, triples from 10, groups of four from 8.
NEIGHBOURS = ((2, 15), (3, 10), (4, 8))


def expanded(scale):
    km, pm, base = network(scale, True)
    groups = set(base)
    widest = max(limit for _, limit in NEIGHBOURS)
    for i, row in enumerate(km[:-1, :-1]):
        nearest = np.argsort(row)[1:widest+1].tolist()
        for size, limit in NEIGHBOURS:
            for others in combinations(nearest[:limit], size - 1):
                groups.add(tuple(sorted((i, *others))))
    return km, pm, sorted(groups)


def cvar(costs, alpha=ALPHA):
    """Mean of the worst (1 - alpha) share of weeks. Needs a whole number of tail weeks."""
    tail = (1 - alpha) * len(costs)
    k = int(round(tail))
    if k < 1 or abs(tail - k) > 1e-9:
        raise ValueError("Choose alpha so the tail holds a whole number of weeks")
    return float(np.sort(costs)[-k:].mean())


def risk(costs):
    return (1 - RISK) * float(np.mean(costs)) + RISK * cvar(costs)


def departures(visits):
    count = np.zeros(PERIODS)
    for t, _, _, counts in visits:
        count[t] += sum(counts)
    return count


def resources(net, visits, demand, handling):
    """Trucks active at each departure and forecast containers loaded."""
    busy = np.zeros(PERIODS)
    loads = np.zeros(PERIODS)
    for t, d, g, counts in visits:
        busy[t] += sum(counts)
        loads[t] += demand[t, d][:, g].sum() / REPS
        if t % 2 == 0:
            minutes = metrics(net[0], g, t)[:, 1] + CAPACITY * handling
            busy[t+1] += np.dot(counts, minutes > 360)
    return busy, loads


def assignment(net, visits, handling, manifest=None):
    """Assign identical trucks. Reserve full-load time and start a fresh shift daily."""
    fleet = 0
    for day in range(6):
        returns = []
        for t in (2*day, 2*day+1):
            start = 360 * (t % 2)
            for slot, gap, group, counts in visits:
                if slot != t:
                    continue
                durations = metrics(net[0], group, slot)[:, 1] + CAPACITY * handling
                for pos in np.repeat(np.arange(len(counts)), counts):
                    duration = durations[pos]
                    if start + duration > 1440:
                        raise ValueError("Trip overlaps next day")
                    truck = next((i for i, back in enumerate(returns) if back <= start), None)
                    if truck is None:
                        truck = len(returns)
                        returns.append(start + duration)
                    else:
                        returns[truck] = start + duration
                    if manifest is not None:
                        stops = group if pos == len(group) else (group[pos],)
                        km = net[0]
                        order = min(permutations(stops), key=lambda seq: km[-1, seq[0]] +
                                    sum(km[i, j] for i, j in zip(seq, seq[1:])) + km[seq[-1], -1])
                        manifest.append((t, gap, truck + 1, round(float(duration), 4),
                                         " ".join(f"S{i+1:03}" for i in group),
                                         " ".join(f"S{i+1:03}" for i in order)))
        fleet = max(fleet, len(returns))
    return fleet


SPECS = (
    # name, scenario-cost weight, CVaR share of that weight, transport budget
    ("linked-mean", 1.0, 0.0, None),
    ("linked-cvar", 1.0, RISK, None),
    ("budget-mean", 1.0, 0.0, BUDGET),
    ("budget-cvar", 1.0, RISK, BUDGET),
)


def combine(net, train, handling, seeds, specs=SPECS):
    """Choose one weekly column per store with fleet, door and loading constraints.

    The scenario term mixes expected recourse with its CVaR, linearized as in
    Rockafellar and Uryasev (2000): eta + sum(u) / ((1 - alpha) S), u_s >= r_s - eta.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix, hstack, vstack
    from tutorial.albert_heijn_207 import schedule_options

    groups = sorted({v.stores for seed in seeds for v in seed} |
                    {(i,) for i in range(len(net[1]))})
    options = schedule_options((*net[:2], groups), train)
    columns = sorted({tuple(path) for rows in options.values() for _, path in rows})
    n, stores = len(columns), len(net[1])
    cover = np.zeros((stores, n))
    fleet = np.zeros((PERIODS, n))
    load = np.zeros((PERIODS, n))
    doors = np.zeros((PERIODS, n))
    planned = np.zeros(n)
    recourse = np.zeros((REPS, n))
    for i, path in enumerate(columns):
        cover[list(path[0].stores), i] = 1
        fleet[:, i], load[:, i] = resources(net, path, train, handling)
        doors[:, i] = departures(path)
        planned[i] = sum(counts @ metrics(net[0], group, t)[:, 2]
                         for t, _, group, counts in path)
        recourse[:, i] = opportunities(net, path, train)[0] - planned[i]
    target = sum(v.sum() for (_, d), v in train.items() if d == 1) / REPS / PERIODS
    cheapest = milp(planned, integrality=1, bounds=Bounds(0, 1),
                    constraints=LinearConstraint(csc_matrix(cover), 1, 1),  # pyright: ignore[reportArgumentType]
                    options={"mip_rel_gap": 0.0})
    if not cheapest.success:
        raise RuntimeError(cheapest.message)
    # x = timetable columns, peak fleet, 12 load deviations, eta, REPS tail excesses.
    m = n + 1 + PERIODS
    width = m + 1 + REPS
    base = np.zeros((stores + 4*PERIODS, m))
    base[:stores, :n] = cover
    base[stores:stores+PERIODS, :n] = fleet
    base[stores:stores+PERIODS, n] = -1
    base[stores+PERIODS:stores+2*PERIODS, :n] = doors
    base[-2*PERIODS:, :n] = np.vstack((load, -load))
    base[-2*PERIODS:, n+1:] = -np.tile(np.eye(PERIODS), (2, 1))
    upper = np.repeat([1., 0., DOCKS * WINDOW, target, -target],
                      [stores, PERIODS, PERIODS, PERIODS, PERIODS])
    lower = np.where(np.arange(len(upper)) < stores, 1., -np.inf)
    rows = hstack([csc_matrix(base), csc_matrix((len(upper), 1 + REPS))])
    # u_s + eta - r_s x >= 0
    tail = hstack([csc_matrix(-recourse), csc_matrix((REPS, 1 + PERIODS)),
                   csc_matrix(np.ones((REPS, 1))), csc_matrix(np.eye(REPS))])
    budget_row = csc_matrix(np.r_[planned, np.zeros(width - n)][None])
    bounds = Bounds(np.r_[np.zeros(m), -np.inf, np.zeros(REPS)], np.inf)
    integrality = np.arange(width) < n
    for name, weight, share, budget in specs:
        blocks = [rows, tail]
        lo, hi = [lower, np.zeros(REPS)], [upper, np.full(REPS, np.inf)]
        if budget is not None:
            blocks.append(budget_row)
            lo.append(np.array([-np.inf]))
            hi.append(np.array([(1 + budget) * cheapest.fun]))
        matrix, lb, ub = vstack(blocks).tocsc(), np.concatenate(lo), np.concatenate(hi)
        constraints = LinearConstraint(matrix, lb, ub)  # pyright: ignore[reportArgumentType]
        obj = np.r_[planned + weight * (1 - share) * recourse.mean(axis=0), LEASE,
                    np.full(PERIODS, BALANCE), weight * share,
                    np.full(REPS, weight * share / ((1 - ALPHA) * REPS))]
        result = milp(obj, integrality=integrality, bounds=bounds, constraints=constraints,
                      options={"mip_rel_gap": 0.0005, "time_limit": 3600})
        if result.status != 0 or result.x is None:
            raise RuntimeError(result.message)
        chosen = np.flatnonzero(result.x[:n] > .5)
        yield name, sorted(v for i in chosen for v in columns[i])


def credit_rules(offers):
    """At most one discount per wave. Index hurdles by remaining weekly credits."""
    greedy = np.zeros((PERIODS, 3))
    yield "hire", greedy[:, :0]
    for k in (1, 2, 3):
        yield "greedy", greedy[:, :k]
        for threshold in (200, 300, 400):
            rule = np.full((PERIODS, k), float(threshold))
            rule[-1] = 0
            yield f"cfa-{threshold}", rule
    later = np.zeros(len(offers))
    dla = np.zeros((PERIODS, 1))
    future = np.zeros(3)
    vfa = np.zeros_like(greedy)
    for t in reversed(range(PERIODS)):
        dla[t, 0] = later.mean()
        later = np.where(offers[:, t] >= dla[t, 0], offers[:, t], later)
        vfa[t] = future
        ordered = np.sort(np.column_stack((offers[:, t], np.tile(future, (len(offers), 1)))))
        future = ordered[:, 1:].mean(axis=0)[::-1]
    yield "dla", dla
    for k in (1, 2, 3):
        yield "vfa", vfa[:, :k]


def charge(offers, hurdles):
    """Net cost of buying and using standby. The fee applies to unused trips too."""
    k = hurdles.shape[1]
    bill = np.full(len(offers), FEE * k)
    left = np.full(len(offers), k)
    for t, prices in enumerate(hurdles):
        if k:
            use = (left > 0) & (offers[:, t] > 0) & (offers[:, t] >= prices[left-1])
            bill[use] -= (PREMIUM - 1) * offers[use, t]
            left[use] -= 1
    return bill


def run_case(params, net, name, p, week, manifest=None):
    handling = params.minutes_per_container
    train = intervals(samples(week, 800+p, True))
    validation = intervals(samples(week, 1000+p, False))
    test = intervals(samples(week, 2000+p, False))
    narrow = network(params.scale, True)
    candidates = dict(schedules(narrow, train, ("joint", "scenario")))
    candidates["expanded"] = next(schedules(net, train, ("joint",)))[1]
    candidates.update(combine(net, train, handling, list(candidates.values())))
    cheapest = min(sum(counts @ metrics(net[0], g, t)[:, 2] for t, _, g, counts in visits)
                   for visits in candidates.values())
    selection = {}
    for key, visits in candidates.items():
        audit(net, visits, train)
        jobs = trips(net, visits, train, handling)
        if departures(visits).max() > DOCKS * WINDOW:
            continue
        depot = schedule(jobs)
        overhead = LEASE * depot.fleet + BALANCE * depot.imbalance
        _, offers = opportunities(net, visits, train)
        val, live = opportunities(net, visits, validation)
        rule, h = min(credit_rules(offers), key=lambda x: risk(val + charge(live, x[1])))
        transport = sum(counts @ metrics(net[0], g, t)[:, 2] for t, _, g, counts in visits)
        selection[key] = (risk(val + charge(live, h)) + overhead, rule, h, depot, overhead,
                          transport <= (1 + BUDGET) * cheapest + 1e-6, jobs)
    winner = min(selection, key=lambda x: selection[x][0])
    held = min((k for k in selection if selection[k][5]), key=lambda x: selection[x][0])
    actual = sum(v.sum(axis=1) for (_, d), v in test.items() if d == 1)
    reference = None
    for key, visits in candidates.items():
        if key not in selection:
            continue
        score, rule, h, depot, overhead, within, jobs = selection[key]
        naive = simultaneous(jobs)
        if manifest is not None and key in ("expanded", winner, held):
            manifest.extend((name, p+1, key, *trip) for trip in itinerary(net, visits, jobs, depot))
        (km, minutes, _), regular = assess(net, visits, test)
        minutes += week.sum()/100 * handling
        plan = historical_cost(km, minutes, RATES)
        check, offers = opportunities(net, visits, test)
        np.testing.assert_allclose(regular, check)
        total = regular + charge(offers, h) + overhead + actual * handling * RATES[1]/60
        if reference is None:
            reference = total
        delta = total - reference
        yield dict(panel=name, problem=p+1, policy=key, selected=key == winner,
                   within_budget=within, held=key == held,
                   trips=sum(sum(v.trucks) for v in visits), km=km, minutes=minutes,
                   planned=plan, published_E=COST[p, 4], gap_pct=100*(plan/COST[p, 4]-1),
                   fleet=depot.fleet, fleet_at_opening=naive.fleet,
                   imbalance=depot.imbalance, imbalance_at_opening=naive.imbalance,
                   peak_bin=depot.profile.max(), depot_gap=depot.gap,
                   credits=h.shape[1], dispatch=rule, validation_score=score,
                   operating=total.mean(), cvar90=cvar(total), vs_baseline=delta.mean(),
                   half_width=1.96 * delta.std(ddof=1)/np.sqrt(REPS))


def itinerary(net, visits, jobs, depot):
    """Truck, clock time, duration and stop order for every booked trip."""
    km = net[0]
    for job, start, truck in zip(jobs, depot.starts, depot.trucks):
        t, gap, group, _ = visits[job.visit]
        stops = group if job.position == len(group) else (group[job.position],)
        order = min(permutations(stops), key=lambda seq: km[-1, seq[0]] +
                    sum(km[i, j] for i, j in zip(seq, seq[1:])) + km[seq[-1], -1])
        leave = 360 * (t % 2) + 15 * start
        yield (t, f"{leave // 60:02}:{leave % 60:02}", gap, truck + 1, round(job.minutes, 4),
               round(job.load, 4), " ".join(f"S{i+1:03}" for i in group),
               " ".join(f"S{i+1:03}" for i in order))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    manifest = [] if args.manifest else None
    params = calibrate()
    net = expanded(params.scale)
    rows = []
    for name, panel in panels().items():
        for p, week in enumerate(panel):
            for row in run_case(params, net, name, p, week, manifest):
                rows.append(row)
                print(name, p+1, row["policy"], row["selected"], row["held"],
                      *(round(row[k], 2) for k in ("planned", "gap_pct", "fleet", "imbalance",
                                                   "operating", "cvar90", "vs_baseline")),
                      flush=True)
    if args.manifest:
        with args.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["panel", "problem", "policy", "slot", "depart", "coverage_slots",
                             "truck", "max_minutes", "planned_load", "group", "visit_order"])
            writer.writerows(manifest or [])
    if args.export:
        with args.export.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
