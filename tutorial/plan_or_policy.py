"""Chapter 15: the best fixed plan against a rule that looks at the stock.

The warehouse of ``tutorial.forecasting`` can bring one pallet forward each week.
A plan decides all four weeks on day one. A policy decides on the day.
Run with ``python -m tutorial.plan_or_policy``.
"""

import numpy as np

import cimba as cb
from tutorial.forecasting import HISTORY, WEEKS, DemandForecast, Warehouse

ALWAYS = 10_000.0           # more stock than the warehouse can ever have
CHOICES = ("-", "Mon", "Tue")


class PlannedWarehouse(Warehouse):
    """Expedite on days that were chosen before the month began."""

    plan: cb.Param[int] = 0     # one base-3 digit per week: no, Monday or Tuesday

    @cb.function
    def reorder_point(self, day: int, orders: int) -> float:
        week = int(cb.now() / 7)
        choice = (self.plan // 3**week) % 3
        return ALWAYS if day == choice - 1 else 0.0


def simulate(warehouse, *, replications=10_000):
    warehouse.demand = cb.inputs.generated(DemandForecast(HISTORY), tag="warehouse.demand",
                                           record=True)
    study = cb.Experiment(warehouse, window=cb.Window(duration=7 * WEEKS),
                          replications=replications, seed=42)
    return study.run(on_failure="raise")[warehouse]


def every_plan(**settings):
    """All 81 plans on the same months."""
    warehouse = PlannedWarehouse()
    warehouse.plan = cb.sweep(*range(3**WEEKS))  # pyright: ignore[reportAttributeAccessIssue]
    return simulate(warehouse, **settings)


def policy(**settings):
    warehouse = Warehouse()
    warehouse.threshold = 40
    return simulate(warehouse, **settings)


def days(plan):
    return " ".join(CHOICES[plan // 3**week % 3] for week in range(WEEKS))


def main():
    plans, rule = every_plan(), policy()
    mean = plans.cost.mean()
    best = int(mean.argmin())
    print(f"{'':<34}{'Expedited':>9}{'Stockout':>10}{'Cost':>9}")
    for name, months, i in ((f"No expediting ({days(0)})", plans, 0),
                            (f"Best plan ({days(best)})", plans, best),
                            ("Policy (stock below 40)", rule, 0)):
        print(f"{name:<34}{months.expedited.mean()[i]:>9.2f}"
              f"{(months.lost.values[i] > 0).mean():>10.1%}{months.cost.mean()[i]:>9.2f}")
    change = cb.Samples(np.vstack((plans.cost.values[best], rule.cost.values[0]))).compare(a=0, b=1)
    lower, upper = change.confidence_interval(0.95)
    print(f"Policy minus best plan  {change.difference:+.2f} euros "
          f"(95% CI [{lower:+.2f}, {upper:+.2f}])")


if __name__ == "__main__":
    main()
