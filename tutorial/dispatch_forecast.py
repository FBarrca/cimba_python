"""Chapter 10. Dispatch order and delivery times.

Run with python -m tutorial.dispatch_forecast. A van makes two round trips.
The departure time of the second trip depends on the duration of the first.
Requires pycimba[sklearn].
"""

import numpy as np

import cimba as cb


# Example trips. Round-trip km, stops, minutes after 07:00, duration in minutes.
TRIPS = np.array([
    [8,  6,  0, 27], [18, 12,  0, 52], [10,  8, 45, 50], [16, 10, 30, 55],
    [8, 10, 40, 43], [18,  7, 50, 63], [16, 12,  0, 49], [10,  6, 35, 40],
    [8,  8, 55, 53], [18, 14, 20, 67], [10, 12,  0, 42], [16,  7, 60, 63],
    [8, 12, 25, 46], [18,  8,  0, 45], [10,  7, 65, 50], [16, 15, 45, 72],
    [8,  9,  0, 36], [18, 16, 65, 75], [10, 10, 50, 51], [16,  9,  0, 42],
])


FEATURES = ("km", "stops", "departure")


def fit(trips):
    from sklearn.linear_model import LinearRegression

    return LinearRegression().fit(trips[:, :3], trips[:, 3])


def residuals(fitted, trips):
    return trips[:, 3] - fitted.predict(trips[:, :3])


class Van(cb.Model):
    north: cb.Input[int] = cb.inputs.dist.dice(low=8, high=16, tag="north")
    south: cb.Input[int] = cb.inputs.dist.dice(low=6, high=12, tag="south")
    error: cb.IndexedInput[float] = cb.IndexedInput(size=2)
    duration: cb.Input[float]
    north_first: cb.Param[bool] = True
    late: cb.Output[int] = 0
    cost: cb.Output[float]

    @cb.process
    def deliver(self):
        north = self.north.next()
        south = self.south.next()
        for i in range(2):
            if (i == 0) == self.north_first:
                minutes = self.duration.predict(18, north, cb.now()) + self.error[0]
                due = 95
            else:
                minutes = self.duration.predict(8, south, cb.now()) + self.error[1]
                due = 105
            cb.hold(max(1, round(minutes)))
            if cb.now() > due:
                self.late += 1
        self.cost = 0.50 * cb.now() + 40 * self.late


def simulate(fitted, trips, *, replications=10_000, record=False):
    van = Van()
    van.duration = cb.inputs.sklearn(fitted, metadata={"features": FEATURES}, record=record)
    van.north_first = cb.sweep(True, False)  # pyright: ignore[reportAttributeAccessIssue]
    errors = residuals(fitted, trips)
    van.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), tag="trip-error")
    study = cb.Experiment(van, replications=replications, seed=42)
    return study.run(on_failure="raise")[van]


def main():
    fitted = fit(TRIPS)
    days = simulate(fitted, TRIPS)
    lower, upper = days.cost.summary().confidence_interval()
    print("First trip     Late      Cost          95% CI")
    for i, name in enumerate(("North", "South")):
        print(f"{name:<11} {days.late.mean()[i]:7.1%}   {days.cost.mean()[i]:7.2f}"
              f"    [{lower[i]:.2f}, {upper[i]:.2f}]")
    change = days.cost.compare(a=0, b=1)
    lo, hi = change.confidence_interval()
    print(f"South first minus North first  {change.difference:+.2f} euros "
          f"(95% CI [{lo:+.2f}, {hi:+.2f}])")


if __name__ == "__main__":
    main()
