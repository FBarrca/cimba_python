"""The discrete-event simulation of one 21-day trajectory.

Each actor is a PyCimba process acting at its own time of day: the depot
posts releases, the suppliers use stock, the dispatcher sends trucks, each
truck is a spawned model that unloads stop by stop, and the night close
charges storage. The rules each process applies live in transition.py.
All day and supplier indices start at zero.
"""
import enum

import numpy as np
from numba import njit

import cimba as cb
from .data import (
    DAILY_HOURS, HOURS, INITIAL, LIMIT, N, RELEASE, SHARE, T, request,
    EXCESS as EXCESS_COST, SHORT as SHORT_COST,
    PRIOR_PLAN, PRIOR_RELEASE, PRIOR_LIMIT,
)
from .policy import build, dispatch, sampled
from .transition import (  # noqa: F401  (book, morning, receive: public API)
    S_MAX, arrival_day, book, freight, morning, receive, schedule, serve, storage,
)

WINDOW = cb.Window(duration=float(T))


@njit
def draw(day, shocks):
    """Exogenous information: today's synthetic requests from one draw per supplier."""
    requests = np.empty(N, dtype=np.int64)
    for i in range(N):
        requests[i] = request(day, i, shocks[i])
    return requests


@njit
def released(day, supply):
    """The region's share of today's depot release, rounded down."""
    return int(np.floor(supply * RELEASE[day]))


@njit
def opening_stock(cover=5, supply=SHARE):
    """Opening balances on May 27.

    ``cover=0`` returns the published ``initial_inventory`` column of each
    site's ``per_commodity.csv``, as the original benchmark does. A positive
    cover is a sensitivity scenario: start May 20 from that same column and
    replay May 20–26 using only the May 20 vintage and an incumbent rule.
    """
    stock = INITIAL.copy()
    if cover == 0:
        return stock
    pipeline = np.zeros(T * N, dtype=np.int64)
    for day in range(len(PRIOR_RELEASE)):
        morning(stock, int(np.floor(supply * PRIOR_RELEASE[day])), PRIOR_PLAN[day])
        routes = build(day, stock, PRIOR_PLAN, cover, 0., 400., PRIOR_LIMIT)
        freight, _ = book(day, stock, pipeline, routes)
        assert np.isfinite(freight)
        receive(day, stock, pipeline)
    assert pipeline.sum() == 0
    return stock


# The daily clock, in days. Every change has its own time of day.
USE = 6 / 24       # depot release posted; suppliers use stock held since last night
DECIDE = 7 / 24    # the dispatcher sees the state and commits today's trucks
DEPART = 8 / 24    # trucks leave the depot and drive at most DAILY_HOURS a day
CLOSE = 22 / 24    # night close: excess above each site's limit is charged


@njit
def unload_time(day, hours):
    """Clock time at which a drop reached after ``hours`` of driving is unloaded.

    A truck drives from DEPART for DAILY_HOURS, rests overnight and resumes at
    DEPART, so every drop lands between DEPART and DEPART + DAILY_HOURS of its
    arrival day (transition.arrival_day): after that morning's use, before its
    night close. Units unloaded today are first usable tomorrow morning.
    """
    return arrival_day(day, hours) + DEPART + (hours % DAILY_HOURS) / 24


@njit
def state():
    """Empty local arrays shaped like the live state: stock, due, history."""
    return (np.zeros(N + 1, dtype=np.int64), np.zeros(T * N, dtype=np.int64),
            np.zeros(T * N, dtype=np.int64))


@njit
def load(network, stock, due, history):
    """Copy the live state into local arrays, for the rules and the policy."""
    for i in range(N + 1):
        stock[i] = network.stock[i]
    for k in range(T * N):
        due[k] = network.due[k]
        history[k] = network.history[k]


@njit
def save(network, stock, due, history):
    """Write local arrays back to the live state. No process runs in between."""
    for i in range(N + 1):
        network.stock[i] = stock[i]
    for k in range(T * N):
        network.due[k] = due[k]
        network.history[k] = history[k]


# What happened, for the event log (``Network.log``). Rows are
# (clock time, event, truck number, site, units, euros); -1 means "none".
class Event(enum.IntEnum):
    RELEASE = 0  # the depot receives empties
    USE = 1      # a supplier uses reusable stock
    SHORT = 2    # a supplier buys substitutes
    DEPART = 3   # a truck leaves (site: first stop, units: load, euros: freight)
    UNLOAD = 4   # a truck unloads at a supplier
    EXCESS = 5   # night charge for stock above a site's limit


class Truck(cb.Model):
    """One route, spawned by the dispatcher. It drops units stop by stop."""

    network: cb.Ref["Network"]
    day: int
    number: int
    stops: cb.Array[int]  # (supplier, units) x S_MAX, (-1, 0) for an unused stop

    @cb.process
    def drive(self):
        here = N
        hours = 0
        for s in range(S_MAX):
            site = self.stops[2 * s]
            units = self.stops[2 * s + 1]
            if site < 0:
                break
            hours += HOURS[here, site]
            cb.hold(unload_time(self.day, hours) - cb.now())
            self.network.stock[site] += units
            self.network.note(Event.UNLOAD, self.number, site, units, 0.0)
            self.network.unloads.record(cb.now())
            self.network.unloads.record(site)
            self.network.unloads.record(units)
            self.network.due[arrival_day(self.day, hours) * N + site] -= units
            here = site
        cb.release(self)


class Network(cb.Model):
    """One 21-day trajectory as a discrete-event simulation.

    Shared state: ``stock`` (suppliers 0..N-1, depot N) and ``due``, the
    dispatcher's ledger of units on trucks by arrival day and supplier.
    Four processes act on it at their own times each day, and every route
    is a spawned ``Truck``. Only the suppliers' process reads the request
    shocks, so the policy never sees tomorrow.
    """

    opening_cover: cb.Param[int] = 0  # 0: published initial_inventory
    mode: cb.Param[int] = 0
    buffer: cb.Param[float] = 0.0
    horizon: cb.Param[int] = 3
    priority: cb.Param[float] = 0.0
    supply: cb.Param[float] = SHARE  # regional share of depot releases
    futures: cb.Param[int] = 10  # imagined futures per decision, mode 5 only
    shock: cb.Input[float] = cb.inputs.dist.normal()
    imagined: cb.Input[float] = cb.inputs.dist.normal()  # the planner's own draws

    stock: cb.Array[int] = cb.Array(N + 1)
    due: cb.Array[int] = cb.Array(T * N)
    history: cb.Array[int] = cb.Array(T * N)  # observed requests, day-major
    invalid: bool = False
    prior_supply: int = 0  # reusable units that could exist before today's release
    unavoidable: int = 0

    total: cb.Output[float] = 0.0
    transport: cb.Output[float] = 0.0
    shortage: cb.Output[float] = 0.0
    depot_excess: cb.Output[float] = 0.0
    supplier_excess: cb.Output[float] = 0.0
    fill: cb.Output[float] = 1.0
    trucks: cb.Output[int] = 0
    stops: cb.Output[int] = 0
    substitutes: cb.Output[int] = 0
    requested: cb.Output[int] = 0
    fill_ceiling: cb.Output[float] = 1.0
    opening_short: cb.Output[int] = 0
    manifest: cb.Dataset = cb.Dataset()  # rows of day, then (supplier, units) x 3
    shipped: cb.Dataset = cb.Dataset()  # daily dispatch volumes, in units
    closing: cb.Dataset = cb.Dataset()  # nightly reusable units, including transit
    unloads: cb.Dataset = cb.Dataset()  # rows of clock time, supplier, units
    log: cb.Dataset = cb.Dataset()  # the event log; see Event
    sent_trucks: int = 0

    @cb.on_start
    def open(self):
        # Never score an incomplete or infeasible trajectory as a cheap solution.
        if (self.supply < 0 or self.horizon < 1 or not 0 <= self.mode <= 5
                or self.futures < 1 or not 0 <= self.opening_cover <= 10):
            self.invalid = True
            return
        opening = opening_stock(self.opening_cover, self.supply)
        for i in range(N + 1):
            self.stock[i] = opening[i]
        self.prior_supply = opening.sum()

    @cb.function
    def note(self, event: int, truck: int, site: int, units: int, euros: float) -> None:
        """Add one row to the event log. Costs nothing unless the log is captured."""
        self.log.record(cb.now())
        self.log.record(event)
        self.log.record(truck)
        self.log.record(site)
        self.log.record(units)
        self.log.record(euros)

    @cb.process
    def depot(self):
        """The plant posts the region's share of today's empties."""
        for day in range(T):
            cb.hold(day + USE - cb.now())
            if self.invalid:
                return
            units = released(day, self.supply)
            self.stock[N] += units
            self.note(Event.RELEASE, -1, N, units, 0.0)

    @cb.process
    def suppliers(self):
        """Production asks for packaging; stock short of the request is substituted."""
        stock, due, history = state()
        shocks = np.empty(N)
        for day in range(T):
            cb.hold(day + USE - cb.now())
            if self.invalid:
                return
            # One draw per supplier, even on a day when its plan is zero.
            for i in range(N):
                shocks[i] = self.shock.next()
            requests = draw(day, shocks)
            load(self, stock, due, history)
            history[day * N:(day + 1) * N] = requests
            for i in range(N):
                used = min(requests[i], stock[i])
                if used > 0:
                    self.note(Event.USE, -1, i, used, 0.0)
                if requests[i] > used:
                    self.note(Event.SHORT, -1, i, requests[i] - used,
                              float(SHORT_COST[i] * (requests[i] - used)))
            wanted, missing, penalty = serve(stock, requests)
            save(self, stock, due, history)
            self.requested += wanted
            self.substitutes += missing
            self.shortage += penalty
            # Even a perfectly pooled network cannot use today's release yet.
            self.unavoidable = max(self.unavoidable, self.requested - self.prior_supply)
            self.prior_supply += released(day, self.supply)
            if day == 0:
                self.opening_short = missing
                self.unavoidable = max(self.unavoidable, missing)

    @cb.process
    def dispatcher(self):
        """Each morning: observe, decide, validate the manifest, send the trucks."""
        stock, due, history = state()
        for day in range(T):
            cb.hold(day + DECIDE - cb.now())
            if self.invalid:
                return
            load(self, stock, due, history)
            # The policy gets copies. It cannot touch the live state.
            if self.mode == 5:
                # Only this policy draws imagined futures, from its own input.
                noise = np.empty((self.futures, self.horizon, N))
                for k in range(self.futures):
                    for h in range(self.horizon):
                        for i in range(N):
                            noise[k, h, i] = self.imagined.next()
                routes = sampled(day, stock.copy(), due.copy(), history.copy(), self.buffer,
                                 self.horizon, self.supply, noise)
            else:
                routes = dispatch(day, stock.copy(), due.copy(), history.copy(), self.mode,
                                  self.buffer, self.horizon, self.supply, self.priority)
            cost, visits, sent = freight(day, stock[N], routes)
            if not np.isfinite(cost):
                self.invalid = True
                cb.end_trial()
            stock[N] -= sent
            schedule(day, due, routes)
            save(self, stock, due, history)
            self.transport += cost
            self.trucks += len(routes)
            self.stops += visits
            self.shipped.record(sent)
            for r in range(len(routes)):
                row = routes[r]
                self.manifest.record(day)
                for value in row:
                    self.manifest.record(value)
                self.sent_trucks += 1
                price, _, load_units = freight(day, sent, routes[r:r + 1])
                self.note(Event.DEPART, self.sent_trucks, row[0], load_units, price)
                truck = cb.spawn(Truck, network=self, day=day, number=self.sent_trucks,
                                 stops=2 * S_MAX)
                for k in range(2 * S_MAX):
                    truck.stops[k] = row[k]

    @cb.process
    def night(self):
        """Charge excess above tonight's limits; count units on hand and on trucks."""
        stock, due, history = state()
        for day in range(T):
            cb.hold(day + CLOSE - cb.now())
            if self.invalid:
                return
            load(self, stock, due, history)
            depot, suppliers = storage(day, stock)
            for i in range(N + 1):
                over = stock[i] - LIMIT[day, i]
                if over > 0:
                    self.note(Event.EXCESS, -1, i, over, float(EXCESS_COST[i] * over))
            self.depot_excess += depot
            self.supplier_excess += suppliers
            self.closing.record(stock.sum() + due.sum())

    @cb.on_end
    def score(self):
        if self.invalid:
            self.total = np.inf
            return
        if self.requested:
            self.fill_ceiling = 1.0 - self.unavoidable / self.requested
            self.fill = 1.0 - self.substitutes / self.requested
        self.total = self.transport + self.shortage + self.depot_excess + self.supplier_excess
