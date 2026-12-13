"""Chapter 13. Forecasting afternoon parcel volume with scikit-learn.

uv run --extra sklearn python -m tutorial.parcel_forecast
"""

import numpy as np
from sklearn.linear_model import LinearRegression

import cimba as cb


# One row per day, in date order. Columns are morning and afternoon counts.
HISTORY = np.array([
    [110, 142], [82, 103], [125, 146], [97, 129], [118, 135], [90, 110],
    [135, 162], [100, 119], [80, 107], [115, 145], [130, 149], [95, 116],
    [102, 117], [87, 124], [116, 140], [121, 164], [96, 109], [112, 134],
    [130, 168], [93, 113], [105, 121], [120, 151], [88, 98], [108, 139],
])


def fit(history):
    train, validation = np.split(history, 2)
    model = LinearRegression().fit(train[:, :1], train[:, 1])
    errors = validation[:, 1] - model.predict(validation[:, :1])
    return model, errors


class Depot(cb.Model):
    morning: cb.Input[int] = cb.inputs.dist.dice(low=80, high=135, tag="morning")
    forecast: cb.Input[float]
    error: cb.Input[float]
    threshold: cb.Param[int] = 140

    booked: cb.Output[bool] = False
    overflow: cb.Output[int] = 0
    cost: cb.Output[float] = 0.0

    @cb.process
    def sort(self):
        cb.hold(4)  # Noon, four hours after opening
        expected = self.forecast.predict(self.morning.next())
        self.booked = expected > self.threshold

        cb.hold(4)  # End of the afternoon shift
        actual = round(expected + self.error.next())
        capacity = 180 if self.booked else 140
        self.overflow = max(0, actual - capacity)
        self.cost = 4.0 * self.overflow
        if self.booked:
            self.cost += 36.0


THRESHOLDS = (130, 140, 150)


def simulate(model, errors, *, replications=10_000, record=False):
    depot = Depot()
    depot.forecast = cb.inputs.sklearn(model, record=record)
    depot.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), length=1, tag="error")
    depot.threshold = cb.sweep(*THRESHOLDS)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Experiment(depot, replications=replications, seed=42)
    return study.run(on_failure="raise")[depot]


def main():
    days = simulate(*fit(HISTORY))
    lower, upper = days.cost.summary().confidence_interval()
    print("Threshold   Booked   Overflow   Cost/day     95% CI")
    for i, threshold in enumerate(THRESHOLDS):
        print(f"{threshold:>9} {days.booked.mean()[i]:8.1%} {days.overflow.mean()[i]:10.2f}"
              f" {days.cost.mean()[i]:10.2f}   [{lower[i]:.2f}, {upper[i]:.2f}]")


if __name__ == "__main__":
    main()
