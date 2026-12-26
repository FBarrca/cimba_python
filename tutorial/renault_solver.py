"""Consolidate fixed daily manifests with HiGHS. Run with the highs extra."""

from itertools import combinations, permutations

import pyomo.environ as pyo

import cimba as cb
from tutorial.renault import (
    CAPACITY, HOURS, KM, LIMIT, MAX_HOURS, N, PER_KM, STOP, VEHICLE, Packaging,
)


def catalogue():
    """Cheapest feasible open route for each set of up to three suppliers."""
    if sum(sorted(LIMIT[1:].max(axis=1))[-3:]) > CAPACITY:
        raise ValueError("This network needs explicit quantity constraints")
    for size in (1, 2, 3):
        for stops in combinations(range(1, N), size):
            options = []
            for order in permutations(stops):
                legs = list(zip((0,) + order, order))
                if sum(HOURS[i, j] for i, j in legs) <= MAX_HOURS:
                    km = sum(KM[i, j] for i, j in legs)
                    options.append((int(VEHICLE + size * STOP + PER_KM * km), order))
            if options:
                yield min(options)


ROUTES = tuple(catalogue())
COUNT = len(ROUTES)


def problem():
    m = pyo.ConcreteModel()
    m.required = pyo.Param(range(1, N), mutable=True)
    m.take = pyo.Var(range(COUNT), domain=pyo.Binary)

    def cover(m, s):
        visits = [m.take[r] for r, (_, stops) in enumerate(ROUTES) if s in stops]
        return sum(visits) == m.required[s]

    def freight(m):
        return sum(cost * m.take[r] for r, (cost, _) in enumerate(ROUTES))

    m.cover = pyo.Constraint(range(1, N), rule=cover)
    m.cost = pyo.Objective(rule=freight)
    return m


class Consolidated(Packaging):
    selected: cb.Dataset = cb.Dataset()
    departure: cb.Dataset = cb.Dataset()

    @cb.solvers.highs(problem(), mip_gap=0.0, warm_start=False)
    def plan(self, m):
        for s in range(1, N):
            m.required[s] = int(self.load[s] > 0)

    @cb.function
    def price_routes(self) -> None:
        plan = self.plan()
        self.freight += int(round(plan.objective))
        for r in range(COUNT):
            if plan.take[r] > 0.5:
                self.selected.record(r)
                self.departure.record(cb.now())
                self.trips += 1


def solve():
    model = Consolidated()
    model.selected.capture()
    model.departure.capture()
    model.deliveries.capture()
    model.scenario = 2
    model.horizon = cb.sweep(1, 3, 5)  # pyright: ignore[reportAttributeAccessIssue]
    return cb.Experiment(model, seed=12).run(on_failure="raise")[model]


if __name__ == "__main__":
    result = solve()
    print(COUNT, "candidate routes")
    for i, days in enumerate((1, 3, 5)):
        print(days, *(f"{name}={getattr(result, name).values[i].item():.0f}"
                      for name in ("trips", "substitutes", "freight", "excess", "cost")))
