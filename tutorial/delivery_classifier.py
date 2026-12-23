"""Chapter 12: choose a departure time that keeps overtime rare.

uv run --extra sklearn python -m tutorial.delivery_classifier
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

import cimba as cb


# Minutes after 14:00, delivery attempts, unsuccessful attempts
HISTORY = np.array([
    [0, 100, 52], [60, 110, 49], [120, 105, 30], [180, 95, 22],
    [240, 120, 14], [300, 100, 9], [360, 90, 5],
])


def training_rows(history):
    minutes, attempts, misses = history.T
    arrivals = np.repeat(minutes, attempts)
    failed = np.concatenate([np.arange(n) < m for n, m in zip(attempts, misses)])
    return arrivals[:, None], failed


def fit(history):
    return LogisticRegression().fit(*training_rows(history))


class Van(cb.Model):
    departure: cb.Param[int] = 0
    risk: cb.Input[float]
    travel: cb.Input[float] = cb.inputs.dist.uniform(low=8.0, high=16.0, tag="travel")
    draw: cb.Input[float] = cb.inputs.dist.uniform(tag="door")
    probabilities: cb.Array[float] = cb.Array(2)

    missed: cb.Output[int] = 0
    overtime: cb.Output[float] = 0.0
    cost: cb.Output[float] = 0.0

    @cb.process
    def deliver(self):
        cb.hold(self.departure)
        for stop in range(12):
            cb.hold(self.travel.next())
            self.risk.predict_proba(self.probabilities, cb.now())
            if self.draw.next() < self.probabilities[1]:
                self.missed += 1
                cb.hold(2)
            else:
                cb.hold(6)
        self.overtime = max(0.0, cb.now() - 300)
        self.cost = 12.0 * self.missed + self.overtime


DEPARTURES = (60, 70, 75, 80, 85, 90)  # Minutes after 14:00


def simulate(classifier, *, fixed=False, replications=10_000, record=False):
    van = Van()
    van.risk = cb.inputs.sklearn(classifier, record=record)
    van.departure = cb.sweep(*DEPARTURES)
    if fixed:
        van.travel = cb.inputs.trace([12.0] * 12)
    study = cb.Experiment(van, replications=replications, seed=42)
    return study.run(on_failure="raise")[van]


def clock(minutes):
    return f"{14 + minutes // 60:02d}:{minutes % 60:02d}"


def main():
    classifier = fit(HISTORY)
    fixed = simulate(classifier, fixed=True)
    routes = simulate(classifier)
    fixed_risk = (fixed.overtime.values > 0).mean(axis=1)
    risk = (routes.overtime.values > 0).mean(axis=1)
    cost = routes.cost.mean()
    print("Leave   Missed   Cost/route   Overtime risk   If always 12 min")
    for i, departure in enumerate(DEPARTURES):
        print(f"{clock(departure)} {routes.missed.mean()[i]:8.2f} {cost[i]:12.2f}"
              f" {risk[i]:15.2%} {fixed_risk[i]:18.2%}")

    allowed = np.flatnonzero(risk <= 0.05)
    if len(allowed):
        best = allowed[cost[allowed].argmin()]
        print(f"Cheapest departure meeting the target: {clock(DEPARTURES[best])}")
    else:
        print("No departure meets the target.")


if __name__ == "__main__":
    main()
