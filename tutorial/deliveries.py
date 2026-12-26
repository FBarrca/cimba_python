"""Send idle trucks toward stores before they call.

Run all three experiments from the repository root, or name one of ``tune``,
``compare`` and ``slack``::

    uv run --extra highs python -m tutorial.deliveries compare
"""

import argparse

import numpy as np
import pyomo.environ as pyo

import cimba as cb


SIDE, DEPOT, FLEET, MAX_FLEET = 10, 44, 12, 13  # a 10 by 10 city, one block is 1 km
TOTE, TOTES = 10, 6  # cases in a tote, totes on a truck
STEP, HOUR, DAY, DAYS = 5, 12, 120, 5  # minutes in a step, then steps, steps and days
FAR = 2 * SIDE  # farther than any trip
PER_KM, PER_WAIT, PER_LOST = 0.85, 0.50, 12.0  # euros per km, open call and step, lost case
PER_CASE, PER_TRUCK = 0.12, 315.0  # euros a day per case on the shelf, truck with driver

# Store addresses by district, north to south. The last digit is the column.
BLOCKS = np.array([
    2, 3, 5, 7,
    11, 12, 13, 14, 15, 16, 18,
    20, 21, 23, 24, 25, 26, 27, 28,
    31, 32, 33, 35, 36, 37, 38, 39,
    40, 42, 43, 46, 48,
    51, 52, 54, 55, 57, 58,
    60, 61, 62, 63, 65, 67, 68, 69,
    71, 72, 73, 74, 75, 77, 78,
    80, 82, 83, 84, 86, 87, 88,
    92, 94, 95, 97,
])
STORES = len(BLOCKS)
OPENING = np.random.default_rng(12).integers(4, 14, STORES)


def demand(rng, n):
    """Cases wanted per step and store. The north peaks at 10:00, the south at 16:00."""
    hour = np.arange(DAY)[:, None] // HOUR
    peak = np.where(BLOCKS < 50, 2, 8)
    rate = (0.09 + 0.38 * np.exp(-0.5 * ((hour - peak) / 1.4)**2)) * (0.8 + BLOCKS % 5 / 10)
    mood = rng.lognormal(-0.02, 0.2, (n // (DAY * STORES), DAY // HOUR, 1))  # good and bad hours
    return rng.poisson(rate * mood[:, hour[:, 0]]).ravel().astype(float)


# Sixty past days. Each runs on into the next morning, so late forecasts can look past closing.
PAST = demand(np.random.default_rng(2026), 61 * DAY * STORES).reshape(61, DAY, STORES)
SO_FAR = np.pad(np.hstack([PAST[:-1], PAST[1:]]), ((0, 0), (1, 0), (0, 0))).cumsum(axis=1)
MEAN = len(SO_FAR)  # one more row, the average day
SO_FAR = np.concatenate([SO_FAR, SO_FAR.mean(axis=0, keepdims=True)])


def assignment():
    """Give every truck at most one store and every store at most one truck."""
    m = pyo.ConcreteModel()
    m.trucks, m.stores = pyo.RangeSet(0, MAX_FLEET - 1), pyo.RangeSet(0, STORES - 1)
    m.value = pyo.Param(m.trucks, m.stores, mutable=True, initialize=-1.0)
    m.send = pyo.Var(m.trucks, m.stores, domain=pyo.NonNegativeReals)
    m.one_store = pyo.Constraint(
        m.trucks, rule=lambda m, i: sum(m.send[i, s] for s in m.stores) <= 1)
    m.one_truck = pyo.Constraint(
        m.stores, rule=lambda m, s: sum(m.send[i, s] for i in m.trucks) <= 1)
    m.total = pyo.Objective(
        expr=sum(m.value[i, s] * m.send[i, s] for i, s in m.send), sense=pyo.maximize)
    return m


class Trip(cb.Model):
    """Bring one tote to a store. An empty truck also reloads at the depot."""

    net: cb.Ref["Deliveries"]
    truck: int
    store: int

    @cb.process
    def drive(self):
        net, i, s = self.net, self.truck, self.store
        cb.hold(net.travel(net.place[i], BLOCKS[s]))
        net.place[i] = BLOCKS[s]
        cb.hold(STEP)
        net.stock[s] += TOTE
        net.age[s] = 0
        net.coming[s] = 0
        net.delivered += 1
        net.totes[i] -= 1
        if net.totes[i] == 0:
            cb.hold(net.travel(net.place[i], DEPOT))
            net.place[i] = DEPOT
            net.bays.acquire()
            cb.hold(2 * STEP)
            net.bays.release()
            net.totes[i] = TOTES
        net.busy[i] = 0
        cb.release(self)


class Deliveries(cb.Model):
    """Five trading days in a row. We skip the nights."""

    sales: cb.Input[float] = cb.inputs.generated(
        demand, length=DAYS * DAY * STORES, tag="deliveries.sales")
    traffic: cb.Input[float] = cb.inputs.dist.uniform(tag="deliveries.traffic")
    bays: cb.Resource = cb.Resource(capacity=2)

    # The lookahead
    ahead: cb.Param[int] = 6  # steps, 0 waits for calls
    buffer: cb.Param[float] = 0.0  # cases on top of the forecast
    odds: cb.Param[bool] = False  # look at every past day, not only at the average day
    chance: cb.Array[float] = cb.Array(STORES)  # that the store calls in time
    steps: cb.Array[float] = cb.Array(STORES)  # until it calls
    # Other places for slack
    trigger: cb.Param[int] = 3  # a store calls at this stock
    fleet: cb.Param[int] = FLEET

    stock: cb.Array[int] = cb.Array(OPENING.tolist())
    age: cb.Array[int] = cb.Array(STORES)  # steps since the call
    coming: cb.Array[int] = cb.Array(STORES)  # a truck is on its way
    place: cb.Array[int] = cb.Array([DEPOT] * MAX_FLEET)
    totes: cb.Array[int] = cb.Array([TOTES] * MAX_FLEET)
    busy: cb.Array[int] = cb.Array(MAX_FLEET)
    wanted: int = 0
    lost: int = 0
    waiting: int = 0
    delivered: int = 0
    shelf: int = 0
    blocks: int = 0
    early: int = 0

    fill: cb.Output[float]
    wait: cb.Output[float]  # minutes per delivery
    early_km: cb.Output[float]  # per day, driven before a call
    km: cb.Output[float]  # per day
    cases: cb.Output[float]  # mean stock of all stores together
    wait_cost: cb.Output[float]  # daily open-order penalties
    lost_cases: cb.Output[float]  # unmet demand per day
    loss_cost: cb.Output[float]  # daily cost of unfilled demand
    cost: cb.Output[float]  # euros per day

    @cb.process
    def operate(self):
        for step in range(DAYS * DAY):
            self.sell()
            self.dispatch(step % DAY)
            cb.hold(STEP)
        self.report()

    @cb.function
    def sell(self) -> None:
        for s in range(STORES):
            wanted = int(self.sales.next())
            sold = min(wanted, self.stock[s])
            self.stock[s] -= sold
            self.wanted += wanted
            self.lost += wanted - sold
            self.shelf += self.stock[s]
            if self.stock[s] <= self.trigger:
                self.age[s] += 1
                self.waiting += 1

    @cb.function
    def steps_to_call(self, day: int, s: int, now: int) -> int:
        """When would the store call if today went like this day? 0 means not in time."""
        for k in range(1, self.ahead + 1):
            sold = SO_FAR[day, now + k, s] - SO_FAR[day, now, s]
            if sold + self.buffer >= self.stock[s] - self.trigger:
                return k
        return 0

    @cb.function
    def look_ahead(self, s: int, now: int) -> None:
        first, last = (0, MEAN) if self.odds else (MEAN, MEAN + 1)
        calls, total = 0, 0
        for day in range(first, last):
            k = self.steps_to_call(day, s, now)
            calls += k > 0
            total += k
        self.chance[s] = calls / (last - first)
        self.steps[s] = total / max(1, calls)

    @cb.function
    def worth(self, s: int, km: int) -> float:
        """Euros for heading to a store that may call. Without a call the trip is wasted."""
        return (self.chance[s] * PER_WAIT * (FAR - km - self.steps[s])
                - (1 - self.chance[s]) * PER_KM * km)

    @cb.solvers.highs(assignment(), warm_start=False)
    def match(self, m, now: int):
        for s in range(STORES):
            if self.coming[s]:
                continue
            called = self.stock[s] <= self.trigger
            if not called:
                self.look_ahead(s, now)
            for i in range(self.fleet):
                if not self.busy[i]:
                    km = self.distance(self.place[i], BLOCKS[s])
                    if called:  # 100 puts real calls first
                        m.value[i, s] = 100 + FAR - km + self.age[s] + self.trigger - self.stock[s]
                    elif self.chance[s] > 0:
                        m.value[i, s] = self.worth(s, km)

    @cb.function
    def dispatch(self, now: int) -> None:
        plan = self.match(now)
        for i in range(self.fleet):
            for s in range(STORES):
                if plan.send[i, s] < 0.5:
                    continue
                if self.stock[s] <= self.trigger:
                    self.busy[i] = 1
                    self.coming[s] = 1
                    cb.spawn(Trip, net=self, truck=i, store=s)
                elif self.place[i] != BLOCKS[s]:  # one block, then decide again
                    self.place[i] = self.toward(self.place[i], BLOCKS[s])
                    self.blocks += 1
                    self.early += 1

    @cb.function
    def distance(self, a: int, b: int) -> int:
        return abs(a // SIDE - b // SIDE) + abs(a % SIDE - b % SIDE)

    @cb.function
    def toward(self, a: int, b: int) -> int:
        if a // SIDE != b // SIDE:
            return a + SIDE if b > a else a - SIDE
        return a + 1 if b > a else a - 1

    @cb.function
    def travel(self, a: int, b: int) -> float:
        """Minutes for the trip. Traffic adds up to half."""
        km = self.distance(a, b)
        self.blocks += km
        return km * STEP * (1 + 0.5 * self.traffic.next())

    @cb.function
    def report(self) -> None:
        self.fill = 1 - self.lost / self.wanted
        self.wait = self.waiting * STEP / self.delivered
        self.early_km = self.early / DAYS
        self.km = self.blocks / DAYS
        self.cases = self.shelf / (DAYS * DAY)
        self.wait_cost = self.waiting * PER_WAIT / DAYS
        self.lost_cases = self.lost / DAYS
        self.loss_cost = self.lost * PER_LOST / DAYS
        self.cost = (self.km * PER_KM + self.cases * PER_CASE + self.fleet * PER_TRUCK
                     + self.wait_cost + self.loss_cost)


# What we compare. ``tune`` found the horizon and the buffer.
WAIT = dict(ahead=0)
FORECAST = dict(ahead=9)
BUFFERED = dict(ahead=9, buffer=0.5)
ODDS = dict(ahead=9, odds=True)


def run(rows, weeks, seed):
    """Every row meets the same weeks."""
    names = ("ahead", "buffer", "odds", "trigger", "fleet")
    values = [[row.get(name, getattr(Deliveries(), name)) for name in names] for row in rows]
    net = Deliveries()
    for name, column in zip(names, cb.sweeps(*zip(*values))):
        setattr(net, name, column)
    return cb.Experiment(net, replications=weeks, seed=seed).run(on_failure="raise")[net]


def bad_weeks(results):
    """Mean cost of the most expensive tenth of the weeks, for every row."""
    ranked = np.sort(results.cost.values, axis=1)
    return ranked[:, -max(1, ranked.shape[1] // 10):].mean(axis=1)


def report(names, results):
    """Print the means, with savings against the first row in the same weeks."""
    print(f"{'':20}Fill  Wait min  Early km    Km  Cost €/day   Saving ± SE  Bad weeks €/day")
    for i, name in enumerate(names):
        change = results.cost.compare(a=i, b=0)
        saving = f"{change.difference:+.0f} ± {change.standard_error:.0f}" if i else ""
        print(f"{name:18}{results.fill.mean()[i]:6.1%}{results.wait.mean()[i]:10.1f}"
              f"{results.early_km.mean()[i]:10.0f}{results.km.mean()[i]:6.0f}"
              f"{results.cost.mean()[i]:12,.0f}{saving:>14}{bad_weeks(results)[i]:17,.0f}")


def tune(weeks=30, seed=1):
    """Try every buffer with every horizon."""
    horizons, buffers = (4, 6, 9), (0.0, 0.5, 1.0, 2.0, 3.0)
    options = [dict(buffer=b) for b in buffers] + [dict(odds=True)]
    rows = [WAIT] + [dict(ahead=a, **option) for a in horizons for option in options]
    cost = run(rows, weeks, seed).cost
    savings = [cost.compare(a=i, b=0) for i in range(1, len(rows))]
    print("Saving in €/day against waiting for calls")
    print("Look ahead  " + "".join(f"  buffer {b:<4}" for b in buffers) + "  odds")
    for k, a in enumerate(horizons):
        row = savings[k * len(options):(k + 1) * len(options)]
        print(f"{a * STEP} minutes  " + "".join(
            f"{c.difference:+6.0f} ± {c.standard_error:<4.0f}" for c in row))
    return rows, savings


def compare(weeks=100, seed=2):
    """Test the tuned buffer on new weeks, next to the odds."""
    rows = {"Wait for calls": WAIT, "Mean forecast": FORECAST,
            "Forecast + buffer": BUFFERED, "Odds": ODDS}
    results = run(list(rows.values()), weeks, seed)
    report(rows, results)
    print("\nDaily savings from buffering, paired by week (euros)")
    for i, name in enumerate(rows):
        if i != 2:
            delta = results.cost.values[i] - results.cost.values[2]
            se = delta.std(ddof=1) / np.sqrt(weeks) if weeks > 1 else np.nan
            print(f"vs {name:16} {delta.mean():7.2f} ± {se:5.2f}   cheaper in "
                  f"{(delta > 0).sum()} of {weeks} weeks")
    print("\nMean forecast cost minus buffered cost (euros/day)")
    for name, output, rate in [("Lost sales", results.loss_cost, 1),
                               ("Waiting", results.wait_cost, 1),
                               ("Driving", results.km, PER_KM),
                               ("Inventory", results.cases, PER_CASE)]:
        print(f"{name:16} {rate * (output.mean()[1] - output.mean()[2]):+7.2f}")
    return results


def slack(weeks=50, seed=4):
    """Compare reorder points and dispatch rules with and without a relief truck."""
    plans = [(trigger, name, policy) for trigger in (3, 5)
             for name, policy in [("On order", WAIT), ("Buffered", BUFFERED)]]
    rows = [dict(policy, trigger=trigger, fleet=fleet)
            for trigger, _, policy in plans for fleet in (FLEET, FLEET + 1)]
    results = run(rows, weeks, seed)
    print("Trigger  Dispatch   Trucks  Lost/day  Fill    Wait   Cost/day  Truck value ± SE")
    for i, row in enumerate(rows):
        value = ""
        if i % 2:
            change = results.cost.compare(a=i, b=i-1)
            value = f"{PER_TRUCK + change.difference:8.2f} ± {change.standard_error:.2f}"
        print(f"{row['trigger']:>4}     {plans[i//2][1]:10} {row['fleet']:4}"
              f"{results.lost_cases.mean()[i]:10.1f} {results.fill.mean()[i]:7.2%}"
              f"{results.wait.mean()[i]:6.1f} {results.cost.mean()[i]:9.2f} {value}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Look ahead with a buffer.")
    parser.add_argument("study", nargs="?", choices=("tune", "compare", "slack"))
    chosen = parser.parse_args().study
    for study in (tune, compare, slack):
        if chosen in (None, study.__name__):
            print(f"\n{study.__name__}")
            study()
