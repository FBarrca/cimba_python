"""One buying decision and a two-item purchase order. Run with python -m tutorial.retail_order."""

from itertools import product

import numpy as np
from scipy.stats import lognorm, norm


# Public one-period example. Normalize the cost of a leftover unit to one.
MEAN, CV = 100.0, 0.45
SIGMA = np.sqrt(np.log1p(CV ** 2))
MU = np.log(MEAN) - SIGMA ** 2 / 2
DEMAND = lognorm(s=SIGMA, scale=np.exp(MU))


def target(short, surplus=1.0):
    return DEMAND.ppf(short / (short + surplus))


def expected_cost(stock, short, surplus=1.0):
    """Integrate both tails of the lognormal without sampling."""
    # E[min(D, stock)] = E[D on D <= stock] + stock * P(D > stock).
    with np.errstate(divide="ignore"):  # zero on hand gives z = -infinity
        z = (np.log(stock) - MU) / SIGMA
    sold = MEAN * norm.cdf(z - SIGMA) + stock * norm.sf(z)
    return short * (MEAN - sold) + surplus * (stock - sold)


def purchase(minimum=300, fee=20):
    """Choose feasible units of A and B. Both have a €2 invoice price."""
    menu = [0] + list(range(24, 145, 12))  # two cases or more when buying
    a = {q: expected_cost(15 + q, short=4) for q in menu}
    b = {q: expected_cost(80 + q, short=1) for q in menu}
    options = []
    for x, y in product(menu, repeat=2):
        spend = 2 * (x + y)
        if 0 < spend < minimum:
            continue
        cost = a[x] + b[y] + fee * (spend > 0)
        options.append((cost, x, y))
    return min(options)


def main():
    best = target(short=4)
    baseline = expected_cost(MEAN, short=4)
    optimum = expected_cost(best, short=4)
    print(f"Forecast {MEAN:.0f}, expected cost {baseline:.2f}")
    print(f"Target {best:.2f}, expected cost {optimum:.2f}")
    print(f"Premium for ordering the forecast: {baseline / optimum - 1:.2%}")
    for minimum in (0, 300):
        cost, a, b = purchase(minimum)
        print(f"Minimum €{minimum}: buy {a} A and {b} B, invoice €{2*(a+b)}, cost €{cost:.2f}")


if __name__ == "__main__":
    main()
