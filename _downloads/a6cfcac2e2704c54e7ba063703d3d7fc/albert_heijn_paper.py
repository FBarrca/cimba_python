"""Recalculate published comparisons. Gaur & Fisher (2004), Tables 1–2, p. 819."""

import numpy as np

STORES = 207
CAPACITY = 26
# Monday through Saturday, roll containers per store. Each row is a problem.
MEANS = np.array([
    [10.57, 9.80, 10.27, 13.71, 15.86, 16.36],
    [10.50, 9.66, 10.49, 14.19, 16.25, 17.12],
    [10.62, 9.67, 10.31, 13.73, 16.25, 16.53],
])
MINIMA = np.array([[3, 3, 2, 3, 3, 1],
                   [3, 3, 2, 3, 3, 3],
                   [3, 3, 2, 3, 3, 3]])
PEAKS = np.array([[34, 45, 42, 40, 43, 68],
                  [35, 25, 52, 58, 60, 79],
                  [45, 30, 39, 50, 56, 80]])
# Columns A (historical), B/C (fixed times), D/E (flexible times).
COST = np.array([
    [242751.4, 221732.8, 215414.6, 208323.0, 200463.7],
    [247501.2, 227687.8, 220400.9, 214054.0, 205939.2],
    [243146.8, 223889.2, 217094.6, 209983.2, 202440.1],
])
# Table 2, same row and column order as COST. Minutes include handling.
KM = np.array([
    [84328.7, 72632.1, 69367.3, 64012.0, 59500.6],
    [85740.9, 74611.2, 70826.4, 66042.8, 61566.7],
    [84225.2, 73542.8, 70035.5, 64502.5, 60666.9],
])
MINUTES = np.array([
    [230585, 213784, 208553, 203899, 197716],
    [235268, 219505, 213486, 209314, 202799],
    [231134, 215716, 210088, 205538, 199248],
])
ROUTES_E = np.array([704, 727, 708])


def audit():
    # Allow for rounding to two decimal places before forming the volume bound.
    lower = np.ceil((MEANS - 0.005).sum(axis=1) * STORES / CAPACITY).astype(int)
    savings = 100 * (1 - COST[:, 4, None] / COST[:, [0, 2]])
    return lower, savings


def fit_rates(costs):
    """Estimate cost per kilometre and per hour on the twelve A–D rows only."""
    features = np.stack((KM[:, :4], MINUTES[:, :4] / 60), axis=-1)
    rates, _, _, _ = np.linalg.lstsq(features.reshape(-1, 2), costs[:, :4].ravel(), rcond=None)
    return rates


def historical_cost(km, minutes, rates):
    """Approximate the published aggregate bill, without a route feasibility claim."""
    return rates[0] * km + rates[1] * minutes / 60


def main():
    lower, savings = audit()
    print("Published problems: volume bound, E routes, E vs A (%), E vs C (%)")
    for i, (bound, routes, (a, c)) in enumerate(zip(lower, ROUTES_E, savings), 1):
        print(f"{i}: {bound} {routes} {a:.2f} {c:.2f}")
    print("Mean reductions (%)", savings.mean(axis=0).round(2))
    points = 100 * (COST[:, [1, 2]] - COST[:, [3, 4]]) / COST[:, [0]]
    print("B to D and C to E (points of A)", points.mean(axis=0).round(2))
    rates = fit_rates(COST)
    estimate = historical_cost(KM, MINUTES, rates)
    print("A-D fit (per km, per hour)", rates.round(6))
    print("Problem, reported E, estimated E, difference, time share of A-E saving")
    for i, cost in enumerate(COST[:, 4]):
        predicted = estimate[i, 4]
        time_saving = rates[1] * (MINUTES[i, 0] - MINUTES[i, 4]) / 60
        print(f"{i+1} {cost:.1f} {predicted:.2f} {predicted-cost:+.2f} "
              f"{time_saving / (estimate[i, 0] - predicted):.1%}")


if __name__ == "__main__":
    main()
