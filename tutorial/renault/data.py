"""One region and one packaging type, plus an earlier panel of plan revisions."""
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

_data = json.loads(Path(__file__).with_name("region.json").read_text())
_constants = _data["constants"]
CODES = np.array(_data["codes"], dtype=np.int64)
DATES = tuple(_data["dates"])
PLAN = np.array(_data["plan"])
T, N = PLAN.shape
PRIOR_PLAN = np.array(_data["prior"]["plan"])
PRIOR_RELEASE = np.array(_data["prior"]["release"])
PRIOR_LIMIT = np.array(_data["prior"]["limit"]).T.copy()
RELEASE = np.array(_data["release"])
INITIAL = np.array(_data["initial"])  # per_commodity.csv initial_inventory
NETWORK = _data["network"]
# Share of the depot's releases that belongs to this region: give the 35
# suppliers the same release-to-demand ratio as the whole instance.
SHARE = NETWORK["release"] / NETWORK["demand"] * PLAN.sum() / RELEASE.sum()
LIMIT = np.array(_data["limit"]).T.copy()
EXCESS = np.array(_data["excess"])
SHORT = np.array(_data["short"])
COORD = np.array(_data["coord"])
KM = np.array(_data["km"])
HOURS = np.array(_data["hours"])
CAP = _constants["vehicle_capacity"] // _data["length"]
TRUCK = _constants["vehicle_cost"]
STOP = _constants["stop_cost"]
PER_KM = _constants["km_cost"]
DAILY_HOURS = _constants["nb_transport_hours_per_day"]

# Each row represents count copies of (prior plan, lagged revision, revised plan).
TRAIN = np.array(_data["train"])
VALIDATION = np.array(_data["validation"])


def fit(panel):
    x, lag, y, count = panel.T
    weights = np.sqrt(count)
    design = np.column_stack((x, lag)) * weights[:, None]
    return np.linalg.lstsq(design, y * weights, rcond=None)[0]


LEVEL, LAG = fit(TRAIN)


def validation():
    """One-step errors in packaging units per matched supplier-date."""
    x, lag, y, count = VALIDATION.T
    estimates = {"unchanged": x, "no_lag": LEVEL * x,
                 "fitted": np.maximum(0, LEVEL * x + LAG * lag)}
    return {name: (np.average(abs(y - pred), weights=count),
                   np.sqrt(np.average((y - pred) ** 2, weights=count)))
            for name, pred in estimates.items()}


@njit
def forecast(day, history):
    """Update each supplier's residual from today's request. Never read a future cell."""
    predicted = np.zeros((T, N))
    for i in range(N):
        residual = history[day * N + i] - PLAN[day, i]
        for t in range(day + 1, T):
            predicted[t, i] = max(0.0, LEVEL * PLAN[t, i] + LAG * residual)
            residual = predicted[t, i] - PLAN[t, i]
    return predicted


def innovations(panel):
    """Empirical additive errors grouped by old plan 0, 1–4, 5–9, 10+."""
    x, _, y, count = panel.T
    bucket = np.searchsorted([0, 4, 9], x)
    groups = [np.sort(np.repeat((y - x)[bucket == b], count[bucket == b])) for b in range(4)]
    return np.concatenate(groups), np.cumsum([0] + [len(group) for group in groups])


ERRORS, OFFSETS = innovations(TRAIN)


@njit
def request(day, i, z):
    """Transform a standard normal draw to a discrete, nonnegative synthetic request."""
    x = PLAN[day, i]
    bucket = 0 if x == 0 else 1 if x <= 4 else 2 if x <= 9 else 3
    start, stop = OFFSETS[bucket], OFFSETS[bucket + 1]
    u = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return max(0, x + ERRORS[min(stop - 1, start + int(u * (stop - start)))])


def spreads(panel):
    """The planner's own error model: residual SD of the fitted forecast by plan size.

    Fitted on the training revisions only, like LEVEL and LAG. The test-path
    generator (``request``) instead resamples empirical revisions y - x; the
    planner assumes independent normal errors around its forecast.
    """
    x, lag, y, count = panel.T
    residual = y - np.maximum(0, LEVEL * x + LAG * lag)
    bucket = np.searchsorted([0, 4, 9], x)
    return np.array([np.sqrt(np.average(residual[bucket == b] ** 2, weights=count[bucket == b]))
                     for b in range(4)])


SPREAD = spreads(TRAIN)


@njit
def imagine(day, expected, noise, k):
    """One imagined request path for days day+1.. from standard normals noise[k].

    Only the planner calls this, with draws from its own input. Days beyond
    the noise horizon fall back to the rounded forecast.
    """
    future = np.empty((T, N), dtype=np.int64)
    for t in range(T):
        for i in range(N):
            future[t, i] = int(np.rint(expected[t, i]))
    for h in range(noise.shape[1]):
        t = day + 1 + h
        if t >= T:
            break
        for i in range(N):
            x = PLAN[t, i]
            bucket = 0 if x == 0 else 1 if x <= 4 else 2 if x <= 9 else 3
            future[t, i] = max(0, int(np.rint(expected[t, i] + SPREAD[bucket] * noise[k, h, i])))
    return future
