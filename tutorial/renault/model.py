"""The discrete-event simulation of one 21-day trajectory.

The physics lives in transition.py. This module adds the clock, the
exogenous requests and the bookkeeping. All day and supplier indices start
at zero.
"""
import numpy as np
from numba import njit

import cimba as cb
from .data import INITIAL, N, RELEASE, SHARE, T, request, PRIOR_PLAN, PRIOR_RELEASE, PRIOR_LIMIT
from .policy import build, dispatch, sampled
from .transition import S_MAX, book, morning, receive, storage  # noqa: F401  (public API)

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


class Network(cb.Model):
    """One trajectory. Only the simulator can draw tomorrow's shocks."""

    opening_cover: cb.Param[int] = 0  # 0: published initial_inventory
    mode: cb.Param[int] = 0
    buffer: cb.Param[float] = 0.0
    horizon: cb.Param[int] = 3
    priority: cb.Param[float] = 0.0
    supply: cb.Param[float] = SHARE  # regional share of depot releases
    futures: cb.Param[int] = 10  # imagined futures per decision, mode 5 only
    shock: cb.Input[float] = cb.inputs.dist.normal()
    imagined: cb.Input[float] = cb.inputs.dist.normal()  # the planner's own draws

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

    @cb.process
    def run(self):
        # Never score an incomplete or infeasible trajectory as a cheap solution.
        self.total = np.inf
        if self.supply < 0 or self.horizon < 1 or not 0 <= self.mode <= 5 or self.futures < 1:
            return
        if self.opening_cover < 0 or self.opening_cover > 10:
            return
        stock = opening_stock(self.opening_cover, self.supply)
        pipeline = np.zeros(T * N, dtype=np.int64)
        history = np.zeros(T * N, dtype=np.int64)
        shocks = np.empty(N)
        prior_supply = stock.sum()
        unavoidable = 0
        for day in range(T):
            # One draw per supplier, even on a day when its plan is zero.
            for i in range(N):
                shocks[i] = self.shock.next()
            requests = draw(day, shocks)
            history[day * N:(day + 1) * N] = requests
            wanted, missing, penalty = morning(stock, released(day, self.supply), requests)
            self.requested += wanted
            # Even a perfectly pooled network cannot use today's release yet.
            unavoidable = max(unavoidable, self.requested - prior_supply)
            prior_supply += released(day, self.supply)
            self.substitutes += missing
            self.shortage += penalty
            if day == 0:
                self.opening_short = missing
                unavoidable = max(unavoidable, missing)

            cb.hold(0.125)
            if self.mode == 5:
                # Only this policy draws imagined futures, from its own input.
                noise = np.empty((self.futures, self.horizon, N))
                for k in range(self.futures):
                    for h in range(self.horizon):
                        for i in range(N):
                            noise[k, h, i] = self.imagined.next()
                routes = sampled(day, stock.copy(), pipeline.copy(), history.copy(),
                                 self.buffer, self.horizon, self.supply, noise)
            else:
                routes = dispatch(day, stock.copy(), pipeline.copy(), history.copy(),
                                  self.mode, self.buffer, self.horizon, self.supply,
                                  self.priority)
            available = stock[N]
            freight, visits = book(day, stock, pipeline, routes)
            if not np.isfinite(freight):
                return
            for row in routes:
                self.manifest.record(day)
                for value in row:
                    self.manifest.record(value)
            self.shipped.record(available - stock[N])
            self.transport += freight
            self.trucks += len(routes)
            self.stops += visits

            cb.hold(0.625)
            receive(day, stock, pipeline)
            cb.hold(0.125)
            depot, suppliers = storage(day, stock)
            self.depot_excess += depot
            self.supplier_excess += suppliers
            self.closing.record(stock.sum() + pipeline.sum())
            if day + 1 < T:
                cb.hold(0.125)

        if self.requested:
            self.fill_ceiling = 1.0 - unavoidable / self.requested
            self.fill = 1.0 - self.substitutes / self.requested
        self.total = self.transport + self.shortage + self.depot_excess + self.supplier_excess
