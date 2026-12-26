"""Inventory replenishment with demand forecasts.

Run with python -m tutorial.forecasting. Compare three replenishment rules
on the point forecast and on 100,000 sampled months of daily orders.
"""

import numpy as np

import cimba as cb


WEEKS = 4

# Six weeks of daily orders, including demand we couldn't fill. Example data.
HISTORY = np.array([
    14, 23, 18, 30, 21, 17, 26,
    25, 16, 23, 28, 17, 26, 19,
    20, 33, 23, 25, 19, 34, 25,
    29, 42, 18, 30, 29, 20, 35,
    41, 28, 36, 23, 32, 45, 28,
    28, 42, 21, 33, 31, 37, 29,
])


class DemandForecast:
    """Fit once, then let statsmodels simulate a path from each draw of errors."""

    def __init__(self, history):
        from statsmodels.tsa.holtwinters import SimpleExpSmoothing

        self.fitted = SimpleExpSmoothing(
            history, initialization_method="known", initial_level=history[0],
        ).fit()
        self.errors = self.fitted.resid - self.fitted.resid.mean()

    def path(self, errors):
        # PyCimba uses one row per path. Statsmodels uses one column.
        rows = np.atleast_2d(errors)
        count, length = rows.shape
        orders = self.fitted.simulate(length, repetitions=count, random_errors=rows.T)
        return np.maximum(0, np.rint(orders.T)).reshape(errors.shape)

    def generate(self, rng, length):
        return self.path(rng.choice(self.errors, size=length))

    def generate_batch(self, rngs, length):
        errors = np.stack([rng.choice(self.errors, size=length) for rng in rngs])
        return self.path(errors)


class Warehouse(cb.Model):
    demand: cb.Series[int] = cb.Series(step=1, available_after=0.5)
    threshold: cb.Param[int] = 0
    stock: cb.Output[int] = 100
    expedited: cb.Output[int] = 0
    lost: cb.Output[int] = 0
    cost: cb.Output[float] = 0.0

    @cb.event
    def receive_pallet(self):
        self.stock += 30

    @cb.event
    def receive_truck(self):
        self.stock += 7 * 30

    @cb.function
    def reorder_point(self, day: int, orders: int) -> float:
        return float(self.threshold)

    @cb.process
    def ship_orders(self):
        for week in range(WEEKS):
            # Seven pallets stay on Thursday's truck. One can come early.
            cb.schedule(self.receive_truck, 3)
            pallet = cb.schedule(self.receive_pallet, 3)
            early = False
            for day in range(7):
                cb.hold(0.5)  # order cut-off
                orders = self.demand.now()
                shipped = min(self.stock, orders)
                self.stock -= shipped
                self.lost += orders - shipped

                threshold = self.reorder_point(day, orders)
                if day < 2 and not early and self.stock < threshold:
                    pallet.cancel()
                    cb.schedule(self.receive_pallet, 0.5)
                    early = True
                    self.expedited += 1
                self.cost += 0.10 * self.stock  # overnight storage
                cb.hold(0.5)  # next morning

    @cb.on_end
    def price_month(self):
        self.cost += 60 * self.expedited + 20 * self.lost


def simulate(demand, *, replications=100_000):
    warehouse = Warehouse()
    warehouse.demand = demand
    warehouse.threshold = cb.sweep(0, 40, 60)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Experiment(warehouse, window=cb.Window(duration=7 * WEEKS),
                          replications=replications, seed=42)
    return study.run(on_failure="raise")[warehouse]


def tune_threshold(*, replications=4000, validation=100_000, workers=None):
    """Let the optimizer choose the threshold instead of trying three by hand."""
    warehouse = Warehouse()
    warehouse.demand = cb.inputs.generated(DemandForecast(HISTORY))
    warehouse.threshold = cb.decision(0, 100)  # pyright: ignore[reportAttributeAccessIssue]
    study = cb.Optimization(warehouse, minimize=lambda results: results[warehouse].cost,
                            window=cb.Window(duration=7 * WEEKS),
                            replications=replications, seed=11)
    best = study.run(validation=validation, workers=workers)
    return best[warehouse.threshold], best.estimate


def main():
    forecast = DemandForecast(HISTORY)
    point = np.rint(forecast.fitted.forecast(7 * WEEKS)).astype(int)
    baseline = simulate(cb.inputs.trace(point), replications=1)
    months = simulate(cb.inputs.generated(forecast, record=True))

    cost = months.cost.summary()
    lower, upper = cost.confidence_interval(0.95)
    fixed = baseline.cost.mean()
    expedited = months.expedited.mean()
    stockout = cb.Samples(months.lost > 0).mean()
    print("Rule         Point    Mean            95% CI   Expedited   Stockout")
    for i, rule in enumerate(("Never", "Below 40", "Below 60")):
        print(f"{rule:<10} {fixed[i]:7.2f} {cost.mean[i]:7.2f}"
              f"  [{lower[i]:.2f}, {upper[i]:7.2f}] {expedited[i]:11.2f} {stockout[i]:10.1%}")

    change = months.cost.compare(a=0, b=1)
    lo, hi = change.confidence_interval(0.95)
    print(f"Below 40 minus never  {change.difference:.2f} euros "
          f"(95% CI [{lo:.2f}, {hi:.2f}])")


if __name__ == "__main__":
    main()
