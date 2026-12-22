"""Updating a replenishment forecast as orders arrive.

Fit once with skforecast, then compare three Tuesday decisions on the
same 10,000 four-week demand paths as ``tutorial.forecasting``.

uv run --extra sklearn python -m tutorial.rolling_forecast
"""

import numpy as np

import cimba as cb
from tutorial.forecasting import HISTORY, WEEKS, DemandForecast, Warehouse


LAGS = 2
FEATURES = tuple(f"lag_{i}" for i in range(1, LAGS + 1))


def fit(history):
    import pandas as pd
    from skforecast.recursive import ForecasterRecursive
    from sklearn.ensemble import RandomForestRegressor

    forest = RandomForestRegressor(n_estimators=32, min_samples_leaf=4, random_state=42)
    forecaster = ForecasterRecursive(estimator=forest, lags=LAGS)
    forecaster.fit(y=pd.Series(history))
    return forecaster


def forecast_input(forecaster, *, record=False):
    # This warehouse supplies only the two most recent observations.
    for step in ("transformer_y", "transformer_exog", "differentiation", "window_features"):
        if getattr(forecaster, step) is not None:
            raise ValueError(f"the warehouse would also need to apply {step}")
    if forecaster.exog_in_:
        raise ValueError("the warehouse would also need to supply exogenous inputs")
    row = forecaster.create_predict_X(steps=1)
    # The model passes its lags in this order.
    if tuple(row.columns) != FEATURES:
        raise ValueError(f"expected features {FEATURES}, got {tuple(row.columns)}")
    return cb.inputs.sklearn(forecaster.estimator, metadata={"features": FEATURES}, record=record)


class RollingWarehouse(Warehouse):
    forecast: cb.Input[float]
    # Recent orders, newest first: lag_1, lag_2, ...
    lags: cb.Array[int] = cb.Array([int(x) for x in HISTORY[::-1][:LAGS]])

    @cb.function
    def reorder_point(self, day: int, orders: int) -> float:
        for i in range(len(self.lags) - 1, 0, -1):
            self.lags[i] = self.lags[i - 1]
        self.lags[0] = orders
        tomorrow = self.forecast.predict(self.lags)
        if day == 1:  # Tuesday
            return min(self.threshold, tomorrow)
        return float(self.threshold)


class PerfectInformation(Warehouse):
    # For comparison only. Reveal Wednesday's orders a day early.
    demand: cb.Series[int] = cb.Series(step=1)

    @cb.function
    def reorder_point(self, day: int, orders: int) -> float:
        if day == 1:
            return float(min(self.threshold, self.demand.at(cb.now() + 1)))
        return float(self.threshold)


def simulate(warehouse, demand, *, replications=10_000):
    warehouse.demand = demand
    warehouse.threshold = 40
    study = cb.Experiment(warehouse, window=cb.Window(duration=7 * WEEKS),
                          replications=replications, seed=42)
    return study.run(on_failure="raise")[warehouse]


def compare(forecast, *, replications=10_000):
    demand = cb.inputs.generated(DemandForecast(HISTORY), tag="warehouse.demand",
                                 record=forecast.record)
    updated = RollingWarehouse()
    updated.forecast = forecast
    return [simulate(model, demand, replications=replications)
            for model in (Warehouse(), updated, PerfectInformation())]


def main():
    forecaster = fit(HISTORY)
    months = compare(forecast_input(forecaster))
    cost = cb.Samples(np.vstack([month.cost for month in months]))
    summary = cost.summary()
    lower, upper = summary.confidence_interval()
    print("Tuesday rule     Expedited   Stockout     Mean            95% CI")
    for i, name in enumerate(("Below 40", "Forecast", "Known orders")):
        expedited = months[i].expedited.mean()[0]
        stockout = cb.Samples(months[i].lost > 0).mean()[0]
        print(f"{name:<16} {expedited:9.2f} {stockout:10.1%} {summary.mean[i]:8.2f}"
              f"  [{lower[i]:.2f}, {upper[i]:.2f}]")
    change = cost.compare(a=0, b=1)
    lo, hi = change.confidence_interval()
    print(f"Forecast minus below 40  {change.difference:+.2f} euros "
          f"(95% CI [{lo:+.2f}, {hi:+.2f}])")


if __name__ == "__main__":
    main()
