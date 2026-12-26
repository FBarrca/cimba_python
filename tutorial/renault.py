"""Returnable packaging for 35 suppliers. Run with python -m tutorial.renault."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from numba.extending import register_jitable

import cimba as cb


DATA = json.loads((Path(__file__).parent / "data/renault/case.json").read_text())
DATES = DATA["dates"]
DAYS = len(DATES)
PLANS = tuple(DATA["plans"])
# Row 0 is the depot. Rows 1-35 are suppliers, in the order used to break ties.
FLOWS = np.array(list(DATA["plans"].values()))
LIMIT = np.array(DATA["limits"])
INITIAL = [r["initial_inventory"] for r in DATA["terms"]]
EXCESS = np.array([r["excess_inventory_cost"] for r in DATA["terms"]])
SHORT = np.array([r.get("shortage_cost", 0) for r in DATA["terms"]])
CAPACITY = DATA["costs"]["vehicle_capacity"] // DATA["length"]


N = len(INITIAL)
KM = np.array(DATA["km"])
HOURS = np.array(DATA["hours"])
MAX_HOURS = DATA["costs"]["nb_transport_hours_per_day"]
VEHICLE = DATA["costs"]["vehicle_cost"]
STOP = DATA["costs"]["stop_cost"]
PER_KM = DATA["costs"]["km_cost"]


@register_jitable
def routes(load):
    """Start with the nearest pending supplier, then add up to two nearby stops."""
    pending = np.zeros(N, dtype=np.bool_)
    for s in range(1, N):
        pending[s] = load[s] > 0
    trips = freight = 0
    for first in range(1, N):
        if not pending[first]:
            continue
        trips += 1
        freight += VEHICLE + STOP + PER_KM * KM[0, first]
        pending[first] = False
        hours = HOURS[0, first]
        units = load[first]
        last = first
        for _ in range(2):
            best = 0
            for s in range(1, N):
                if not pending[s] or hours + HOURS[last, s] > MAX_HOURS:
                    continue
                if units + load[s] > CAPACITY:
                    continue
                if best == 0 or KM[last, s] < KM[last, best]:
                    best = s
            if best == 0:
                break
            freight += STOP + PER_KM * KM[last, best]
            hours += HOURS[last, best]
            units += load[best]
            pending[best] = False
            last = best
    return trips, freight


@register_jitable
def manifest(day, stock, forecast, cover, buffer, load):
    """Fill tomorrow's stops in due-date order, then distribute the reserve."""
    available = stock[0]
    target = np.zeros(N, dtype=np.int64)
    for s in range(1, N):
        load[s] = 0
    for due in range(day + 1, min(DAYS, day + cover + 1)):
        for s in range(1, N):
            if forecast[s * DAYS + day + 1] <= stock[s]:
                continue
            target[s] += forecast[s * DAYS + due]
            gap = min(target[s], LIMIT[s, day]) - stock[s] - load[s]
            add = min(available, max(0, gap))
            load[s] += add
            available -= add
    for s in range(1, N):
        if load[s] > 0:
            room = LIMIT[s, day] - stock[s] - load[s]
            extra = min(available, buffer, room)
            load[s] += extra
            available -= extra


class Packaging(cb.Model):
    """Morning use precedes arrivals. Substitute packaging covers a shortfall."""

    scenario: cb.Param[int] = 0
    horizon: cb.Param[int] = 1
    buffer: cb.Param[int] = 0
    stock: cb.Array[int] = cb.Array(INITIAL)
    load: cb.Array[int] = cb.Array(N)
    outlook: cb.Array[int] = cb.Array(N * DAYS)
    closing: cb.Dataset = cb.Dataset()
    deliveries: cb.Dataset = cb.Dataset()
    trips: cb.Output[int] = 0
    shipped: cb.Output[int] = 0
    substitutes: cb.Output[int] = 0
    freight: cb.Output[int] = 0
    shortage: cb.Output[int] = 0
    excess: cb.Output[int] = 0
    cost: cb.Output[int] = 0
    ending: cb.Output[int] = 0

    @cb.process
    def run_days(self):
        for day in range(DAYS):
            self.stock[0] += self.release_today(day)
            for s in range(1, N):
                need = FLOWS[self.scenario, s, day]
                missing = max(0, need - self.stock[s])
                self.substitutes += missing
                self.shortage += missing * SHORT[s]
                self.stock[s] += missing - need
                self.load[s] = 0
            self.dispatch(day)
            # Other lanes can take surplus releases above the depot's overnight allowance.
            self.stock[0] = min(self.stock[0], LIMIT[0, day])
            for s in range(1, N):
                self.closing.record(self.stock[s])
                self.deliveries.record(self.load[s])
                self.excess += max(0, self.stock[s] - LIMIT[s, day]) * EXCESS[s]
            cb.hold(1.0)
        for s in range(1, N):
            self.ending += self.stock[s]
        self.cost = self.freight + self.shortage + self.excess

    @cb.function
    def release_today(self, day: int) -> int:
        return FLOWS[self.scenario, 0, day]

    @cb.function
    def forecast_need(self, s: int, day: int) -> int:
        return FLOWS[0, s, day]

    @cb.function
    def dispatch(self, day: int) -> None:
        for s in range(1, N):
            for t in range(day + 1, min(DAYS, day + self.horizon + 1)):
                self.outlook[s * DAYS + t] = self.forecast_need(s, t)
        manifest(day, self.stock, self.outlook, self.horizon, self.buffer, self.load)
        self.ship()

    @cb.function
    def price_routes(self) -> None:
        count, cost = routes(self.load)
        self.trips += count
        self.freight += cost

    @cb.function
    def ship(self) -> None:
        self.price_routes()
        for s in range(1, N):
            self.stock[s] += self.load[s]
            self.stock[0] -= self.load[s]
            self.shipped += self.load[s]


def ledger(scenario, horizon, buffer=0):
    """Return two date-by-supplier matrices for one replay."""
    model = Packaging()
    model.scenario, model.horizon, model.buffer = scenario, horizon, buffer
    model.closing.capture()
    model.deliveries.capture()
    result = cb.Experiment(model).run(on_failure="raise")[model]
    return (result.deliveries.trial(0, 0)[1].reshape(DAYS, N - 1),
            result.closing.trial(0, 0)[1].reshape(DAYS, N - 1))


def study():
    rows = list(product(range(len(PLANS)), (1, 3, 5), (0, 2, 6)))
    model = Packaging()
    model.scenario, model.horizon, model.buffer = cb.sweeps(*zip(*rows))  # pyright: ignore[reportAttributeAccessIssue]
    results = cb.Experiment(model, seed=12).run(on_failure="raise")[model]
    return rows, results


if __name__ == "__main__":
    rows, results = study()
    columns = ("Plan", "Days", "Reserve", "Trips", "Sent", "End", "Substitutes",
               "Freight", "Shortage", "Excess", "Total")
    fields = (results.trips, results.shipped, results.ending, results.substitutes,
              results.freight, results.shortage, results.excess, results.cost)
    layout = "  ".join("{:>" + str(max(6, len(name))) + "}" for name in columns)
    print(layout.format(*columns))
    for i, (scenario, horizon, buffer) in enumerate(rows):
        print(layout.format(PLANS[scenario], horizon, buffer,
                            *(int(field.values[i].item()) for field in fields)))
