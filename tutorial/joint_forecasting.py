"""Chapter 9. Vehicle positioning with joint demand forecasts.

Run with python -m tutorial.joint_forecasting. Sample 10,000 months of
orders at two depots, then repeat with independent demand forecasts.
"""

from enum import IntEnum

import numpy as np

import cimba as cb
from tutorial.forecasting import WEEKS, DemandForecast


WORKDAYS = 5 * WEEKS
KM_RATE = 0.50

# Each pair gives North and South's orders on the same working day.
# Six weeks of example data, Monday to Friday.
HISTORY = np.array([
    [89, 84], [103, 99], [76, 80], [95, 92], [82, 74],
    [122, 115], [85, 90], [110, 97], [68, 61], [83, 91],
    [104, 100], [141, 128], [84, 98], [75, 73], [98, 97],
    [93, 93], [80, 68], [113, 102], [87, 95], [107, 111],
    [74, 83], [88, 62], [116, 121], [78, 64], [125, 117],
    [105, 89], [94, 103], [109, 112], [89, 73], [88, 96],
])


class JointForecast:
    """Resample the two depots' forecast errors in pairs."""

    def __init__(self, history):
        self.north = DemandForecast(history[:, 0])
        self.south = DemandForecast(history[:, 1])
        self.errors = np.column_stack((self.north.errors, self.south.errors))

    def generate(self, rng, length):
        pairs = rng.choice(self.errors, size=length, axis=0)
        north = self.north.path(pairs[:, 0])
        south = self.south.path(pairs[:, 1])
        return np.column_stack((north, south))


class Base(IntEnum):
    OUTSOURCE = 0
    NORTH = 1
    SOUTH = 2
    HUB = 3


class Network(cb.Model):
    north: cb.Series[int] = cb.Series(step=1)
    south: cb.Series[int] = cb.Series(step=1)
    base: cb.Param[Base] = Base.OUTSOURCE
    both_busy: cb.Output[int] = 0
    delay_days: cb.Output[int] = 0
    empty_km: cb.Output[int] = 0
    outsourced: cb.Output[int] = 0
    cost: cb.Output[float]

    @cb.process
    def dispatch(self):
        north = south = 0  # work carried over from yesterday
        for day in range(WORKDAYS):
            orders_north = self.north.now()
            orders_south = self.south.now()
            if orders_north > 100 and orders_south > 100:
                self.both_busy += 1
            north = max(0, north + orders_north - 100)
            south = max(0, south + orders_south - 100)

            if self.base == Base.NORTH:
                north = max(0, north - 30)
            elif self.base == Base.SOUTH:
                south = max(0, south - 30)
            elif self.base == Base.HUB and north + south > 0:
                self.empty_km += 40
                if north >= south:
                    north = max(0, north - 15)
                else:
                    south = max(0, south - 15)

            if self.base == Base.OUTSOURCE or day == WORKDAYS - 1:
                self.outsourced += north + south
                north = south = 0
            else:
                self.delay_days += north + south
            cb.hold(1)

    @cb.on_end
    def price_month(self):
        hire = 0 if self.base == Base.OUTSOURCE else 225 * WEEKS
        self.cost = hire + 4 * self.delay_days + KM_RATE * self.empty_km + 12 * self.outsourced


def simulate(north, south, *, replications=10_000):
    network = Network()
    network.north = north
    network.south = south
    network.base = cb.sweep(*Base)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Experiment(network, window=cb.Window(duration=WORKDAYS),
                          replications=replications, seed=42)
    return study.run(on_failure="raise")[network]


def hub_premium(months, rate):
    """Reprice the same trips and compare the hub with North, month by month."""
    cost = cb.Samples(months.cost + (rate - KM_RATE) * months.empty_km)
    return cost.compare(a=Base.NORTH, b=Base.HUB)


def main():
    forecast = JointForecast(HISTORY)
    orders = cb.inputs.generated(forecast, columns=("north", "south"))
    joint = simulate(orders["north"], orders["south"])
    independent = simulate(cb.inputs.generated(forecast.north),
                           cb.inputs.generated(forecast.south))

    print("Days over 100 at both depots")
    print(f"Joint {joint.both_busy.mean()[0] / WORKDAYS:.1%}, "
          f"independent {independent.both_busy.mean()[0] / WORKDAYS:.1%}")
    experiments = (("Joint", joint), ("Independent", independent))
    for name, months in experiments:
        cost = months.cost.summary()
        lower, upper = cost.confidence_interval(0.95)
        delay = months.delay_days.mean()
        km = months.empty_km.mean()
        outsourced = months.outsourced.mean()
        print(f"{name} sampling")
        print("Plan       Delay days  Empty km  Outsourced     Mean             95% CI")
        for base in Base:
            print(f"{base.name.title():<10} {delay[base]:10.1f} {km[base]:9.1f}"
                  f" {outsourced[base]:11.1f} {cost.mean[base]:8.2f}"
                  f"  [{lower[base]:.2f}, {upper[base]:.2f}]")

    print("Hub minus North (euros per month)")
    print("Rate/km   Sampling          Mean               95% CI")
    for rate in (KM_RATE, 1.00):
        for name, months in experiments:
            change = hub_premium(months, rate)
            lo, hi = change.confidence_interval(0.95)
            print(f"{rate:7.2f}   {name:<12} {change.difference:+9.2f}"
                  f"  [{lo:+7.2f}, {hi:+7.2f}]")


if __name__ == "__main__":
    main()
