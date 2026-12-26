"""Forecast a revision to the Renault packaging plan, then price the dispatches.

Run with uv run --extra sklearn python -m tutorial.renault_forecast.
"""

import cimba as cb
from tutorial.renault import DAYS, FLOWS, N, Packaging
from tutorial.renault_lookahead import choose


FORECASTS = ("July 12", "July 13", "Regression")


def fit():
    """One pooled scale factor, trained exclusively on the first revision."""
    from sklearn.linear_model import LinearRegression

    # Skip depot releases and the first morning, before any delivery can arrive.
    prior, revised = FLOWS[:2, 1:, 1:]
    return LinearRegression(fit_intercept=False).fit(prior.reshape(-1, 1), revised.ravel())


class ForecastPackaging(Packaging):
    method: cb.Param[int] = 0
    revision: cb.Input[float]
    plan: cb.Array[int] = cb.Array(N * DAYS)
    mae: cb.Output[float] = 0.0

    @cb.on_start
    def prepare(self):
        for s in range(1, N):
            for day in range(1, DAYS):
                if self.method == 2:
                    estimate = self.revision.predict(FLOWS[1, s, day])
                    self.plan[s * DAYS + day] = max(0, round(estimate))
                else:
                    self.plan[s * DAYS + day] = FLOWS[self.method, s, day]

    @cb.function
    def forecast_need(self, s: int, day: int) -> int:
        return self.plan[s * DAYS + day]

    @cb.on_end
    def score(self):
        error = 0
        for s in range(1, N):
            for day in range(1, DAYS):
                error += abs(self.forecast_need(s, day) - FLOWS[self.scenario, s, day])
        self.mae = error / ((N - 1) * (DAYS - 1))


class ForecastRollout(ForecastPackaging):
    """Use the same fitted plan in the rollout instead of the cover rule."""

    @cb.function
    def dispatch(self, day: int) -> None:
        choose(day, self.stock, self.plan, self.horizon, self.load)
        self.ship()


def simulate(fitted, *, record=False, rollout=False):
    model = ForecastRollout() if rollout else ForecastPackaging()
    model.revision = cb.inputs.sklearn(fitted, metadata={"features": ("planned_units",)},
                                       record=record)
    if record:
        model.deliveries.capture()
        model.closing.capture()
    model.scenario = 2
    model.horizon = 5 if rollout else 3
    model.buffer = 0
    model.method = cb.sweep(0, 1, 2)  # pyright: ignore[reportAttributeAccessIssue]
    return cb.Experiment(model, seed=12).run(on_failure="raise")[model]


def compare(*, rollout=False):
    results = simulate(fit(), rollout=rollout)
    return [
        dict(forecast=name, mae=float(results.mae[i, 0]), trips=int(results.trips[i, 0]),
             substitutes=int(results.substitutes[i, 0]), freight=int(results.freight[i, 0]),
             excess=int(results.excess[i, 0]), cost=int(results.cost[i, 0]))
        for i, name in enumerate(FORECASTS)
    ]


if __name__ == "__main__":
    print("Policy     Forecast      MAE  Trips  Substitutes  Freight  Excess   Total")
    for policy in ("3 days", "Rollout"):
        for row in compare(rollout=policy == "Rollout"):
            print("{:<10} {forecast:11} {mae:5.3f} {trips:6} {substitutes:12} {freight:8} "
                  "{excess:7} {cost:7}".format(policy, **row))
