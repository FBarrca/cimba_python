"""Chapter 14. Classifying delivery attempts with scikit-learn.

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
    draw: cb.Input[float] = cb.inputs.dist.uniform(tag="door")
    probabilities: cb.Array[float] = cb.Array(2)

    missed: cb.Output[int] = 0
    overtime: cb.Output[float] = 0.0
    cost: cb.Output[float] = 0.0

    @cb.process
    def deliver(self):
        cb.hold(self.departure)
        for stop in range(12):
            cb.hold(12)
            self.risk.predict_proba(self.probabilities, cb.now())
            if self.draw.next() < self.probabilities[1]:
                self.missed += 1
                cb.hold(2)
            else:
                cb.hold(6)
        self.overtime = max(0.0, cb.now() - 300)
        self.cost = 12.0 * self.missed + self.overtime


DEPARTURES = (0, 60, 120)


def simulate(classifier, *, replications=10_000, record=False):
    van = Van()
    van.risk = cb.inputs.sklearn(classifier, record=record)
    van.departure = cb.sweep(*DEPARTURES)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Experiment(van, replications=replications, seed=42)
    return study.run(on_failure="raise")[van]


def main():
    routes = simulate(fit(HISTORY))
    lower, upper = routes.cost.summary().confidence_interval()
    print("Leave   Missed   Overtime   Cost/route     95% CI")
    for i, departure in enumerate(DEPARTURES):
        print(f"{14 + departure // 60}:00 {routes.missed.mean()[i]:8.2f}"
              f" {routes.overtime.mean()[i]:10.2f} {routes.cost.mean()[i]:12.2f}"
              f"   [{lower[i]:.2f}, {upper[i]:.2f}]")


if __name__ == "__main__":
    main()
