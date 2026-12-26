"""Public benchmark inputs and synthetic hourly order histories."""

import numpy as np

from tutorial.albert_heijn_paper import MEANS

# Archetti et al., Instances_lowcost_H6/abs1n5.dat. Depot first.
XY = np.array([[154, 417], [172, 334], [267, 87], [148, 433], [355, 444], [38, 152]])
DAILY = np.array([65, 91, 75, 43, 64])
HOURS = 6  # trading hours per decision period
PERIODS = 12
STORES = len(DAILY)
# Share of a trading day's demand in each of its twelve hours.
HOURLY = np.array([6, 8, 9, 10, 9, 8, 6, 5, 6, 8, 12, 13]) / 100


def weeks(seed, count, volatility=0.20, problem=1):
    """Shape (weeks, trading hours, stores). One common shock per day."""
    rng = np.random.default_rng(seed)
    if problem not in (1, 2, 3):
        raise ValueError("Choose published problem 1, 2 or 3")
    weekday = MEANS[problem - 1]
    shock = rng.lognormal(-volatility**2 / 2, volatility, (count, 6, 1, 1))
    mean = shock * weekday[None, :, None, None] * HOURLY[None, None, :, None] * DAILY / DAILY.mean()
    return rng.poisson(mean).reshape(count, PERIODS * HOURS, len(DAILY))


def slots(history):
    """Sum hourly orders into the twelve six-hour slots. Shape (weeks, slots, stores)."""
    history = np.asarray(history)
    return history.reshape(len(history), PERIODS, HOURS, STORES).sum(axis=2)


def week(rng, volatility=0.20, problem=1):
    """One week from the same model as weeks(), as slot-by-store orders."""
    weekday = MEANS[problem - 1]
    shock = rng.lognormal(-volatility**2 / 2, volatility, (6, 1, 1))
    mean = shock * weekday[:, None, None] * HOURLY[None, :, None] * DAILY / DAILY.mean()
    return slots(rng.poisson(mean).reshape(1, PERIODS * HOURS, STORES))[0]
