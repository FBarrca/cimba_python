"""Fit paper D on two weeks, freeze parameters, validate and compare policies."""

import argparse
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np

from tutorial.albert_heijn_207 import (
    RADII, RATES, REPS, assess, audit, geography, historical_cost, intervals,
    metrics, panels, samples, schedules,
)
from tutorial.albert_heijn_paper import COST, KM, MINUTES, ROUTES_E

ROUTES_D = np.array([763, 784, 767])


class Calibration(NamedTuple):
    scale: float
    minutes_per_container: float


def network(scale, triples=False):
    """Keep store bearings, neighbours and opening windows fixed throughout."""
    km, pm, groups = geography(RADII["regional"])
    if triples:
        candidates = set(groups)
        for i, row in enumerate(km[:-1, :-1]):
            neighbours = np.argsort(row)[1:4]
            for j in range(3):
                candidates.add(tuple(sorted((i, int(neighbours[j]), int(neighbours[j-1])))))
        groups = sorted(candidates)
    return km * scale, pm, groups


def baseline(net, demand):
    _, visits = next(schedules(net, demand, ("joint",)))
    audit(net, visits, demand)
    return sum((counts @ metrics(net[0], group, slot) for slot, _, group, counts in visits),
               start=np.zeros(3))


def fit(training, km_target, minute_target):
    """Match pooled distance, then time, without fitting route counts or costs."""
    scale = 1.0
    for _ in range(8):
        net = network(scale)
        totals = np.sum([baseline(net, demand) for demand in training], axis=0)
        ratio = km_target / totals[0]
        if abs(ratio - 1) < 0.0001:
            break
        scale *= ratio
    else:
        raise RuntimeError("Distance calibration did not converge")
    volume = sum(sum(rows.sum(axis=1).mean() for (_, d), rows in demand.items() if d == 1)
                 for demand in training)
    handling = (minute_target - totals[1]) / volume
    if handling < 0:
        raise ValueError("Driving and fixed service exceed the target time")
    return Calibration(scale, handling)


def calibrate():
    training = [intervals(samples(week, 800+i, True))
                for i, week in enumerate(panels()["persistent"][:2])]
    return fit(training, KM[:2, 3].sum(), MINUTES[:2, 3].sum())


def experiment(params):
    for name, panel in panels().items():
        for p, week in enumerate(panel):
            train = intervals(samples(week, 800+p, True))
            test = intervals(samples(week, 900+p, False))
            handling = week.sum() / 100 * params.minutes_per_container
            actual = sum(rows.sum(axis=1) for (_, d), rows in test.items() if d == 1)
            handling_cost = actual * params.minutes_per_container * RATES[1] / 60
            for triples in (False, True):
                net = network(params.scale, triples)
                col = 4 if triples else 3
                target = (ROUTES_E if triples else ROUTES_D)[p]
                reference = None
                for rule, visits in schedules(net, train, ("joint", "scenario")):
                    audit(net, visits, train)
                    (km, minutes, _), costs = assess(net, visits, test)
                    minutes += handling
                    planned = historical_cost(km, minutes, RATES)
                    costs = costs + handling_cost
                    if rule == "joint":
                        reference = costs
                    assert reference is not None
                    diff = costs - reference
                    yield dict(panel=name, problem=p+1, comparator="E" if triples else "D",
                               policy=rule, trips=sum(sum(v.trucks) for v in visits),
                               paper_trips=target, km=km, paper_km=KM[p, col],
                               minutes=minutes, paper_minutes=MINUTES[p, col],
                               planned=planned, paper_cost=COST[p, col],
                               error_pct=100*(planned/COST[p, col]-1),
                               simulated=costs.mean(), vs_joint=diff.mean(),
                               half_width=1.96*diff.std(ddof=1)/np.sqrt(REPS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    params = calibrate()
    print(params, flush=True)
    rows = list(experiment(params))
    if args.export:
        with args.export.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(float(v), 4) if isinstance(v, float) else v for k, v in row.items()})
    for row in rows:
        print(row["panel"], row["problem"], row["comparator"], row["policy"],
              *(round(float(row[k]), 2) for k in ("trips", "km", "minutes", "planned",
                                                  "error_pct", "simulated", "vs_joint", "half_width")))


if __name__ == "__main__":
    main()
