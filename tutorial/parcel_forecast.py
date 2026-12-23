"""Chapter 9: book an extra sorter when parcels can wait overnight.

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


DAYS = 5


class Depot(cb.Model):
    morning: cb.Input[int] = cb.inputs.dist.dice(low=80, high=135, tag="morning")
    forecast: cb.Input[float]
    error: cb.Input[float]
    threshold: cb.Param[int] = 150
    count_backlog: cb.Param[bool] = True

    bookings: cb.Output[int] = 0
    parcel_nights: cb.Output[int] = 0
    outsourced: cb.Output[int] = 0
    cost: cb.Output[float] = 0.0

    @cb.process
    def sort(self):
        backlog = 0
        for day in range(DAYS):
            cb.hold(4)  # 08:00 to noon
            forecast = self.forecast.predict(self.morning.next())
            workload = forecast + backlog if self.count_backlog else forecast
            book = workload > self.threshold
            if book:
                self.bookings += 1

            cb.hold(4)  # End of the afternoon shift
            actual = round(forecast + self.error.next())
            capacity = 180 if book else 140
            backlog = max(0, backlog + actual - capacity)
            if day == DAYS - 1:
                self.outsourced = backlog  # The contractor clears the depot on Friday.
            else:
                self.parcel_nights += backlog
                cb.hold(16)  # Until 08:00 tomorrow

        self.cost = 36 * self.bookings + 2 * self.parcel_nights + 4 * self.outsourced


THRESHOLDS = (130, 140, 150, 160)


def simulate(model, errors, *, replications=10_000, record=False):
    depot = Depot()
    depot.forecast = cb.inputs.sklearn(model, record=record)
    depot.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n),
                                      length=DAYS, tag="error")
    depot.threshold = cb.sweep(*THRESHOLDS)
    depot.count_backlog = cb.sweep(False, True)
    study = cb.Experiment(depot, replications=replications, seed=42)
    return study.run(on_failure="raise")[depot]


def main():
    weeks = simulate(*fit(HISTORY))
    print("Threshold   Forecast only   With backlog   Saving/week        95% CI")
    for i, threshold in enumerate(THRESHOLDS):
        # Each threshold gives two rows, first ignoring the backlog, then counting it.
        first = 2 * i
        saving = weeks.cost.compare(a=first + 1, b=first)
        lo, hi = saving.confidence_interval()
        alone, together = weeks.cost.mean()[first:first + 2]
        print(f"{threshold:>9} {alone:15.2f} {together:14.2f} {saving.difference:13.2f}"
              f"    [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
