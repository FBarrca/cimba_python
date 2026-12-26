"""The rules of the regional return network, as plain functions.

The discrete-event simulation in model.py is the reference model: each
actor is a process and each change happens at its own time. These functions
are its rules, each written once. The DES processes call ``serve``,
``freight``, ``schedule``, ``arrival_day`` and ``storage``. The lookahead policy cannot run the DES
inside a decision, so it uses ``step``: the same rules aggregated to one
day, which a test shows reproduces the DES exactly.

State on day t, all integer units:

* ``stock[0:N]`` supplier stock, ``stock[N]`` depot stock;
* ``pipeline[d * N + i]`` units in transit that supplier i receives on the
  evening of day d.

Aggregated to one day, the phases run in this order:

1. ``morning``: post the depot release, then serve requests from supplier
   stock held since last night. Missing units are substituted, never
   backordered.
2. ``book``: validate the whole manifest, debit the depot and schedule each
   drop for its arrival evening. The policy acts between 1 and 2.
3. ``receive``: move tonight's due units into supplier stock.
4. ``storage``: charge units above each site's nightly limit.

``step`` composes 2–4 for tonight with 1 for tomorrow morning: given the
post-decision manifest x_t and tomorrow's requests W_{t+1}, it returns the
cost and leaves S_{t+1} in the arrays.
"""
import numpy as np
from numba import njit

from .data import CAP, DAILY_HOURS, EXCESS, HOURS, KM, LIMIT, N, PER_KM, SHORT, STOP, T, TRUCK

S_MAX = 3  # stops per truck, as InventoryRoutingLNS.jl sets S_max


@njit
def serve(stock, requests):
    """Use only the stock each supplier held since last night. Never backorder.

    Return requested units, substituted units and the substitution charge.
    """
    requested = missing = 0
    penalty = 0.0
    for i in range(N):
        wanted = requests[i]
        served = min(wanted, stock[i])
        stock[i] -= served
        missing += wanted - served
        requested += wanted
        penalty += SHORT[i] * (wanted - served)
    return requested, missing, penalty


@njit
def morning(stock, released, requests):
    """Post ``released`` depot units, then ``serve`` today's requests."""
    stock[N] += released
    return serve(stock, requests)


@njit
def arrival_day(day, hours):
    """A drop reached after ``hours`` of cumulative driving lands on this day.

    Trucks drive at most DAILY_HOURS a day, the rule of the reference code.
    """
    return day + hours // DAILY_HOURS


@njit
def freight(day, depot, routes):
    """Check a whole manifest against the depot stock. Change nothing.

    Each integer row is (first supplier, units, second supplier, units, third
    supplier, units), with (-1, 0) for an unused stop: at most S_MAX = 3 stops,
    as in the reference implementation. Return freight, stops and units sent,
    or infinite freight for an invalid manifest.
    """
    sent = stops = 0
    cost = 0.0
    if routes.shape[1] != 2 * S_MAX:
        return np.inf, 0, 0
    for row in routes:
        load = 0
        hours = 0
        here = N
        ended = False
        for s in range(S_MAX):
            site, units = row[2 * s], row[2 * s + 1]
            if site == -1 and units == 0 and s > 0:
                ended = True
                continue
            if ended or not (0 <= site < N and units > 0):
                return np.inf, 0, 0
            for t in range(s):
                if row[2 * t] == site:
                    return np.inf, 0, 0
            load += units
            hours += HOURS[here, site]
            cost += STOP + PER_KM * KM[here, site]
            stops += 1
            here = site
        if load > CAP or arrival_day(day, hours) >= T:
            return np.inf, 0, 0
        cost += TRUCK
        sent += load
        if sent > depot:
            return np.inf, 0, 0
    return cost, stops, sent


@njit
def schedule(day, pipeline, routes):
    """Enter every drop of a valid manifest under its arrival day and supplier."""
    for row in routes:
        hours = 0
        here = N
        for s in range(S_MAX):
            site, units = row[2 * s], row[2 * s + 1]
            if site < 0:
                break
            hours += HOURS[here, site]
            pipeline[arrival_day(day, hours) * N + site] += units
            here = site


@njit
def book(day, stock, pipeline, routes):
    """Validate the entire manifest, then debit the depot and ``schedule`` each drop.

    A rejected manifest costs infinity and leaves both ledgers unchanged.
    Return freight and stops.
    """
    cost, stops, sent = freight(day, stock[N], routes)
    if not np.isfinite(cost):
        return np.inf, 0
    stock[N] -= sent
    schedule(day, pipeline, routes)
    return cost, stops


@njit
def receive(day, stock, pipeline):
    """Clear only the deliveries due this evening, including short trips sent today."""
    for i in range(N):
        k = day * N + i
        stock[i] += pipeline[k]
        pipeline[k] = 0


@njit
def storage(day, stock, limits=LIMIT):
    """Charge each unit above tonight's free limit at depot and suppliers."""
    depot = EXCESS[N] * max(0, stock[N] - limits[day, N])
    suppliers = 0
    for i in range(N):
        suppliers += EXCESS[i] * max(0, stock[i] - limits[day, i])
    return depot, suppliers




@njit
def step(day, stock, pipeline, routes, released, requests):
    """S_t, x_t, W_{t+1} -> S_{t+1}: tonight's manifest, then tomorrow morning.

    Return the cost of the transition, infinite for an invalid manifest.
    ``released`` and ``requests`` are tomorrow's depot release and requests.
    """
    freight, _ = book(day, stock, pipeline, routes)
    if not np.isfinite(freight):
        return np.inf
    receive(day, stock, pipeline)
    depot, suppliers = storage(day, stock)
    _, _, penalty = morning(stock, released, requests)
    return freight + depot + suppliers + penalty
