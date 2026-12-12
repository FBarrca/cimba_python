"""Cold compilation workload for a parcel fulfillment network.

The warehouse picks and packs individual orders, then chooses one of two
carriers serving each destination. Each carrier has its own compiled tariff
and transit rules. The two queues compete on price, backlog and promised
delivery time. Departures wait for a full load or a deadline. Packages can
need rework in the warehouse or a second delivery attempt at the destination.

Run with `python -m benchmark.compilation fulfillment --size 16`.
"""

import numpy as np

import cimba as cb


class Parcel(cb.Model):
    destination: int
    serial: int
    pieces: int
    kg: float
    priority: int
    booked: float = 0.0
    promised: float = 0.0
    reworked: bool = False
    retried: bool = False
    carrier: cb.Ref["Lane"] | None

    @cb.on_start
    def book(self):
        self.booked = cb.now()
        self.promised = self.booked + (80.0 if self.priority else 165.0)

    @cb.function
    def chargeable(self) -> float:
        return max(self.kg, self.pieces * 0.65)

    @cb.event
    def deliver(self):
        lane = self.carrier
        if lane is not None:
            if not self.retried and lane.attempt.next() < 0.075:
                self.retried = True
                cb.schedule(self.deliver, 45.0)
            else:
                lane.receive(self)
                cb.release(self)


class Lane(cb.Model):
    """One carrier and destination, with a timed, priority-ordered loading bay."""

    capacity: cb.Param[int] = 4
    timeout: cb.Param[float] = 12.0
    line: cb.PriorityStore[Parcel] = cb.PriorityStore()
    changed: cb.Condition = cb.Condition(observe=line)
    road: cb.Input[float] = cb.inputs.dist.uniform(low=0.85, high=1.35)
    attempt: cb.Input[float] = cb.inputs.dist.uniform()
    elapsed: cb.Dataset
    multiplier: float = 1.0
    peak: bool = False
    departures: cb.Output[int] = 0
    delivered: cb.Output[int] = 0
    late: cb.Output[int] = 0
    retries: cb.Output[int] = 0
    fees: cb.Output[float] = 0.0
    mean_minutes: cb.Output[float] = 0.0
    serial_sum: cb.Output[int] = 0

    @cb.on_start
    def start_day(self):
        cb.schedule(self.traffic, 180.0)

    @cb.event
    def traffic(self):
        self.peak = not self.peak
        self.multiplier = 1.4 if self.peak else 1.0
        if self.peak:
            cb.schedule(self.traffic, 90.0)

    @cb.function
    def price(self, kg: float) -> float:
        return kg

    @cb.function
    def transit(self, rush: bool) -> float:
        return 60.0

    @cb.function
    def score(self, order: Parcel) -> float:
        queue_delay = self.timeout * (1 + self.line.length() // self.capacity)
        eta = cb.now() + queue_delay + self.multiplier * self.transit(order.priority > 0)
        penalty = max(0.0, eta - order.promised) * (0.6 if order.priority else 0.2)
        return self.price(order.chargeable()) + penalty

    @cb.predicate
    def full(self) -> bool:
        # The first parcel is already on the truck.
        return self.line.length() >= self.capacity - 1

    @cb.function
    def send(self, order: Parcel, traffic: float) -> None:
        self.fees += self.price(order.chargeable())
        delay = self.transit(order.priority > 0) * traffic
        cb.schedule(order.deliver, delay)

    @cb.process
    def load(self):
        while True:
            first = self.line.get()
            self.changed.wait_until(self.full, self.timeout)
            traffic = self.multiplier * self.road.next()
            self.send(first, traffic)
            count = min(self.capacity - 1, self.line.length())
            for _ in range(count):
                self.send(self.line.get(), traffic)
            self.departures += 1
            cb.hold(1.0 + 0.25 * count)

    @cb.function
    def receive(self, order: Parcel) -> None:
        self.elapsed.record(cb.now() - order.booked)
        self.serial_sum += order.serial
        self.delivered += 1
        if cb.now() > order.promised:
            self.late += 1
        if order.retried:
            self.retries += 1

    @cb.on_end
    def summarize(self):
        if self.delivered:
            self.mean_minutes = self.elapsed.sample_mean()


def _lane(zone, express):
    # Generate specializations to exercise cold compilation of user-defined
    # carrier policies. A larger topology introduces new code as well as data.
    distance = 15.0 + 7.0 * (zone % 13) + 2.0 * (zone // 13)
    if express:
        base = 4.0 + distance * 0.04

        @cb.function
        def price(self, kg: float) -> float:
            return base + 0.8 * min(kg, 5.0) + max(kg - 5.0, 0.0)

        @cb.function
        def transit(self, rush: bool) -> float:
            return 8.0 + distance * (0.45 if rush else 0.65)
    else:
        rate = 0.25 + distance * 0.002

        @cb.function
        def price(self, kg: float) -> float:
            return 1.5 + rate * max(kg, 2.0)

        @cb.function
        def transit(self, rush: bool) -> float:
            return 28.0 + distance * (0.87 if rush else 1.1)

    name = f"{'Express' if express else 'Ground'}{zone}"
    lane = type(name, (Lane,), {"price": price, "transit": transit})()
    if express:
        lane.timeout = 5.0
        lane.capacity = 2
    return lane


class Warehouse(cb.Model):
    orders: cb.Param[int] = 2048
    lanes: list[Lane]
    demand: cb.Array[int]
    gaps: cb.Input[float] = cb.inputs.dist.exponential(mean=0.225)
    attributes: cb.Input[float] = cb.inputs.dist.uniform()
    service: cb.Input[float] = cb.inputs.dist.uniform(low=0.1, high=0.5)
    pick: cb.PriorityStore[Parcel]
    pack: cb.Store[Parcel]
    standard: cb.Resource = cb.Resource(capacity=2)
    overflow: cb.Resource = cb.Resource()
    overflow_uses: cb.Output[int] = 0
    reworks: cb.Output[int] = 0
    sent: cb.Output[int] = 0
    delivered: cb.Output[int] = 0
    max_imbalance: cb.Output[int] = 0

    def __init__(self, zones, orders=2048):
        self.orders = orders
        self.lanes = [_lane(i, express) for i in range(zones) for express in (False, True)]
        self.demand = cb.Array(zones)

    @cb.process
    def arrivals(self):
        for i in range(self.orders):
            cb.hold(self.gaps.next())
            zone = int(self.attributes.next() * len(self.demand))
            pieces = 1 + int(6 * self.attributes.next())
            priority = 1 if self.attributes.next() < 0.3 else 0
            kg = 0.3 + pieces * self.attributes.next() * 2.0
            parcel = cb.spawn(Parcel, serial=i + 1, pieces=pieces, kg=kg,
                              priority=priority, destination=zone)
            self.demand[zone] += 1
            self.pick.put(parcel, priority)

    @cb.process(copies=5)
    def picking(self):
        while True:
            parcel = self.pick.get()
            unit = cb.acquire_any((self.standard, self.overflow), parcel.priority)
            duration = self.service.next() + 0.075 * parcel.pieces
            if unit == 0:
                cb.hold(duration)
                self.standard.release()
            else:
                self.overflow_uses += 1
                cb.hold(1.25 * duration)
                self.overflow.release()
            self.pack.put(parcel)

    @cb.function
    def choose(self, parcel: Parcel) -> Lane:
        index = 2 * parcel.destination
        ground = self.lanes[index]
        express = self.lanes[index + 1]
        if express.score(parcel) < ground.score(parcel):
            return express
        return ground

    @cb.process(copies=2)
    def packing(self):
        while True:
            parcel = self.pack.get()
            cb.hold(self.service.next())
            if not parcel.reworked and self.attributes.next() < 0.04:
                self.reworks += 1
                parcel.reworked = True
                self.pick.put(parcel, parcel.priority + 1)
            else:
                lane = self.choose(parcel)
                parcel.carrier = lane
                lane.line.put(parcel, parcel.priority)
                self.sent += 1

    @cb.on_end
    def reconcile(self):
        for i in range(len(self.demand)):
            count = self.lanes[2 * i].delivered + self.lanes[2 * i + 1].delivered
            self.max_imbalance = max(self.max_imbalance, abs(self.demand[i] - count))
            self.delivered += count


def configure(zones):
    model = Warehouse(zones)
    totals = ("sent", "delivered", "max_imbalance", "overflow_uses", "reworks")
    outputs = [(model, field) for field in totals]
    outputs.extend((lane, field) for lane in model.lanes
                   for field in ("departures", "delivered", "late", "retries",
                                 "fees", "mean_minutes", "serial_sum"))
    return model, cb.Window(duration=1800.0), outputs


def validate(model, result):
    """All destinations must drain, including second delivery attempts."""
    totals = result[model]
    serials = sum(result[lane].serial_sum.values for lane in model.lanes)
    expected = model.orders * (model.orders + 1) // 2
    if (np.any(totals.sent.values != model.orders) or
            np.any(totals.delivered.values != model.orders) or
            np.any(totals.max_imbalance.values != 0) or np.any(serials != expected)):
        raise RuntimeError("The fulfillment network lost or misrouted parcels")
