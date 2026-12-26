"""Daily dispatch rules. Only the simulator draws requests."""
import numpy as np
from numba import njit

from .data import (
    CAP, DAILY_HOURS, EXCESS, HOURS, KM, LIMIT, N, PER_KM, PLAN, RELEASE,
    SHORT, STOP, T, TRUCK, forecast, imagine,
)
from .transition import S_MAX, step

RATE = PLAN.mean(axis=0)
COVER = 5


@njit
def build(day, stock, expected, cover, buffer, priority=0.0, limits=LIMIT):
    """Greedy decrease of a target-deficit cost, for same-evening routes.

    stock includes today's scheduled receipts. Each supplier may occur once.
    Prioritize tomorrow only when a positive service premium is supplied.
    Multi-stop loads fill earlier stops first. We consider both orders of a
    pair, then try appending a third stop (S_MAX = 3, as in the reference code).
    """
    routes = np.empty((N, 2 * S_MAX), dtype=np.int64)
    need = np.zeros(N, dtype=np.int64)
    for i in range(N):
        target = buffer * RATE[i] if day < T - 1 else 0.0
        for t in range(day + 1, min(day + cover + 1, T)):
            target += expected[t, i]
        need[i] = max(0, min(int(np.ceil(target)), limits[day, i]) - stock[i])
    # Reserve scarce stock by due date before grouping drops into trucks.
    # A priority premium applies only to tomorrow's unprotected requirements.
    urgent = np.zeros(N, dtype=np.int64)
    if priority > 0 and day < T - 1:
        allocated = np.zeros(N, dtype=np.int64)
        remaining = stock[N]
        cumulative = np.zeros(N, dtype=np.int64)
        for t in range(day + 1, min(day + cover + 1, T)):
            for i in range(N):
                cumulative[i] += expected[t, i]
                due = max(0, cumulative[i] - stock[i])
                extra = min(remaining, min(need[i], due) - allocated[i])
                allocated[i] += extra
                remaining -= extra
                if t == day + 1:
                    urgent[i] = allocated[i]
        for i in range(N):
            extra = min(remaining, need[i] - allocated[i])
            need[i] = allocated[i] + extra
            remaining -= extra
    left = stock[N]
    count = 0
    while left > 0:
        excess = max(0, left - limits[day, N])
        best = 0.0
        choice = (-1, 0, -1, 0)
        for i in range(N):
            if need[i] == 0:
                continue
            q = min(need[i], left, CAP)
            gain = SHORT[i] * q - (TRUCK + STOP + PER_KM * KM[N, i])
            gain += priority * min(q, urgent[i])
            value = gain + EXCESS[N] * min(q, excess)
            if value > best:
                best = value
                choice = (i, q, -1, 0)
            if q >= min(left, CAP):
                continue
            for j in range(N):
                if j == i or need[j] == 0 or HOURS[N, i] + HOURS[i, j] >= DAILY_HOURS:
                    continue
                r = min(need[j], left - q, CAP - q)
                value = (gain + SHORT[j] * r + priority * min(r, urgent[j]) - STOP - PER_KM * KM[i, j]
                         + EXCESS[N] * min(q + r, excess))
                if value > best:
                    best = value
                    choice = (i, q, j, r)
        if best <= 0:
            break
        i, q, j, r = choice
        # A truck may make up to S_MAX = 3 stops. Append the best third stop
        # to the chosen pair when it adds value and still arrives tonight.
        k, u = -1, 0
        if j >= 0 and q + r < min(left, CAP):
            hours = HOURS[N, i] + HOURS[i, j]
            gain = 0.0
            for m in range(N):
                if m == i or m == j or need[m] == 0 or hours + HOURS[j, m] >= DAILY_HOURS:
                    continue
                w = min(need[m], left - q - r, CAP - q - r)
                value = (SHORT[m] * w + priority * min(w, urgent[m]) - STOP - PER_KM * KM[j, m]
                         + EXCESS[N] * (min(q + r + w, excess) - min(q + r, excess)))
                if value > gain:
                    gain, k, u = value, m, w
        routes[count] = (i, q, j, r, k, u)  # matches 2 * S_MAX columns
        count += 1
        left -= q + r + u
        need[i] = 0
        if j >= 0:
            need[j] = 0
        if k >= 0:
            need[k] = 0
    return routes[:count]


@njit
def realize(day, stock, expected, future, first, horizon, buffer, supply):
    """Score H dispatch nights and the H following mornings on a private copy.

    Uses the simulator's own transition (transition.step). The continuation
    rule plans on the point forecast ``expected``; requests come from the
    integer path ``future``. ``stock`` is the position: tonight's receipts
    already added and nothing else in transit. That is exact here because
    ``build`` only creates drops that arrive the same evening.
    """
    state = stock.copy()
    pipeline = np.zeros(T * N, dtype=np.int64)
    routes = first
    cost = 0.0
    for t in range(day, min(day + horizon, T - 1)):
        if t > day:
            routes = build(t, state, expected, COVER, buffer)
        cost += step(t, state, pipeline, routes, int(RELEASE[t + 1] * supply), future[t + 1])
    return cost


@njit
def rollout(day, stock, expected, first, horizon, buffer, supply):
    """Score one plan on the rounded point forecast (the DLA and combined rules)."""
    future = np.empty((T, N), dtype=np.int64)
    for t in range(T):
        for i in range(N):
            future[t, i] = int(np.rint(expected[t, i]))
    return realize(day, stock, expected, future, first, horizon, buffer, supply)


@njit
def dispatch(day, stock, pipeline, history, mode, buffer, horizon, supply, priority=0.0):
    """Map the morning observation to irrevocable orders, no future random inputs."""
    position = stock.copy()
    for i in range(N):
        position[i] += pipeline[day * N + i]
    if mode == 4:
        return build(day, position, PLAN, horizon, buffer, priority)
    if mode < 2:
        return build(day, position, PLAN, COVER, 0.0 if mode == 0 else buffer)
    expected = forecast(day, history)
    safety = 0.0 if mode == 2 else buffer
    chosen = np.empty((0, 2 * S_MAX), dtype=np.int64)
    low = rollout(day, position, expected, chosen, horizon, safety, supply)
    for cover in (1, 3, COVER, 10):
        trial = build(day, position, expected, cover, safety)
        cost = rollout(day, position, expected, trial, horizon, safety, supply)
        if cost < low:
            chosen, low = trial, cost
    return chosen


@njit
def sampled(day, stock, pipeline, history, buffer, horizon, supply, noise):
    """Sampled-futures lookahead: average each candidate's cost over K futures.

    ``noise`` has shape (K, horizon, N) and comes from the planner's own
    input, never from the request shocks. All five candidates face the same
    K futures, so differences between them are not luck of the draw.
    """
    position = stock.copy()
    for i in range(N):
        position[i] += pipeline[day * N + i]
    expected = forecast(day, history)
    options = [np.empty((0, 2 * S_MAX), dtype=np.int64)]
    for cover in (1, 3, COVER, 10):
        options.append(build(day, position, expected, cover, buffer))
    scores = np.zeros(len(options))
    for k in range(noise.shape[0]):
        future = imagine(day, expected, noise, k)
        for o in range(len(options)):
            scores[o] += realize(day, position, expected, future, options[o],
                                 horizon, buffer, supply)
    return options[np.argmin(scores)]
