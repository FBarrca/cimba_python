"""Chapter 10: which van should take the longer trip?

uv run --extra sklearn python -m tutorial.dispatch_forecast
"""

from enum import IntEnum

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


class Rule(IntEnum):
    FIXED = 0
    EARLIEST_DEADLINE = 1
    LONGEST_TRIP = 2


class Dispatch(cb.Model):
    stops_a: cb.Input[int] = cb.inputs.dist.dice(low=8, high=12, tag="a")
    stops_b: cb.Input[int] = cb.inputs.dist.dice(low=7, high=11, tag="b")
    north: cb.Input[int] = cb.inputs.dist.dice(low=8, high=16, tag="north")
    south: cb.Input[int] = cb.inputs.dist.dice(low=6, high=12, tag="south")
    error: cb.IndexedInput[float] = cb.IndexedInput(size=4)  # A, B, North, South
    duration: cb.Input[float]
    rule: cb.Param[Rule] = Rule.FIXED

    expected_a: float = 0.0
    expected_b: float = 0.0
    returned: bool = False
    north_late: cb.Output[bool] = False
    south_late: cb.Output[bool] = False
    cost: cb.Output[float] = 0.0

    @cb.on_start
    def plan(self):
        self.expected_a = self.duration.predict(8, self.stops_a.next(), 0.0)
        self.expected_b = self.duration.predict(10, self.stops_b.next(), 0.0)

    @cb.process
    def van_a(self):
        cb.hold(round(self.expected_a + self.error[0]))
        self.next_trip(self.expected_a <= self.expected_b)

    @cb.process
    def van_b(self):
        cb.hold(round(self.expected_b + self.error[1]))
        self.next_trip(self.expected_b < self.expected_a)

    @cb.function
    def next_trip(self, planned_north: bool) -> None:
        first_back = not self.returned
        self.returned = True
        if self.rule == Rule.FIXED:
            go_north = planned_north
        elif self.rule == Rule.EARLIEST_DEADLINE:
            go_north = not first_back
        else:
            go_north = first_back

        if go_north:
            minutes = self.duration.predict(18, self.north.next(), cb.now())
            cb.hold(round(minutes + self.error[2]))
            self.north_late = cb.now() > 100
        else:
            minutes = self.duration.predict(8, self.south.next(), cb.now())
            cb.hold(round(minutes + self.error[3]))
            self.south_late = cb.now() > 85
        self.cost += 0.50 * cb.now()  # Each van has been out since 07:00.

    @cb.on_end
    def penalties(self):
        self.cost += 40 * self.north_late + 40 * self.south_late


def simulate(fitted, trips, *, replications=10_000, record=False):
    dispatch = Dispatch()
    dispatch.duration = cb.inputs.sklearn(fitted, metadata={"features": FEATURES}, record=record)
    dispatch.rule = cb.sweep(*Rule)
    errors = residuals(fitted, trips)
    dispatch.error = cb.inputs.generated(lambda rng, n: rng.choice(errors, size=n), tag="trip-error")
    study = cb.Experiment(dispatch, replications=replications, seed=42)
    return study.run(on_failure="raise")[dispatch]


def main():
    days = simulate(fit(TRIPS), TRIPS)
    print("Rule                North late   South late   Cost/day")
    for rule in Rule:
        name = rule.name.replace("_", " ").capitalize()
        print(f"{name:<18} {days.north_late.mean()[rule]:11.1%}"
              f" {days.south_late.mean()[rule]:12.1%} {days.cost.mean()[rule]:10.2f}")
    saving = days.cost.compare(a=Rule.LONGEST_TRIP, b=Rule.FIXED)
    lo, hi = saving.confidence_interval()
    print(f"Saving over fixed  {saving.difference:.2f} euros (95% CI [{lo:.2f}, {hi:.2f}])")


if __name__ == "__main__":
    main()
