"""Chapter 10: when does a demand forecast help the bottling plant?

The plant now runs promotions. A regression forecasts each drink's demand for
the next week, and the policy decides how far to trust it.
Run with ``python -m tutorial.bottling_forecast``. Add ``--tune`` to repeat the
searches for the policy settings, or ``--checks`` to test the forecast's data and
accuracy.
"""
# Decisions replace Param values on the host; pyright types those fields as floats.
# pyright: reportAttributeAccessIssue=false

import argparse
import copy

import numpy as np
from sklearn.linear_model import LinearRegression

import cimba as cb
from cimba import inputs

from tutorial.bottling import (
    DEMAND, ORDER, ORDERS_VARIED, WINDOW, Drink, Plant, Policy, bind, simulate, weekly_trend)

LIFT, DIP = 2.0, 0.7            # demand in a promotion week, and in the week after
WEEK = 7


def promotion_weeks(rng, n):
    """Weekly demand level and promotion calendar, one row per week."""
    promo = np.zeros(n)
    last = -rng.integers(1, 8)
    for week in range(n):
        if week - last >= 5 and rng.random() < 0.3:
            promo[week], last = 1, week
    after = np.r_[0, promo[:-1]]
    trend = weekly_trend(rng, n) * np.where(promo, LIFT, 1) * np.where(after, DIP, 1)
    return np.column_stack((trend, promo))


class ForecastDrink(Drink):
    promo: cb.Series[float] = cb.Series(step=7.0)   # the calendar, known in advance
    forecast: cb.Input[float]
    days: cb.Array[float] = cb.Array(2 * WEEK)      # orders per day, newest first

    @cb.process(priority=1)                         # before the line decides
    def look_ahead(self):
        for i in range(len(self.days)):
            self.days[i] = self.demand
        before = 0.0
        while True:
            self.outlook = self.predict()
            cb.hold(1.0)
            for i in range(len(self.days) - 1, 0, -1):
                self.days[i] = self.days[i - 1]
            self.days[0] = self.recorded() - before
            before = self.recorded()

    @cb.function
    def recorded(self) -> float:
        """Pallets ordered so far, shipped or not."""
        return self.ordered

    @cb.function
    def predict(self) -> float:
        """Demand over the next seven days, relative to the mean."""
        last = previous = 0.0
        for i in range(WEEK):
            last += self.days[i] / (WEEK * self.demand)
            previous += self.days[i + WEEK] / (WEEK * self.demand)
        return max(0.2, self.forecast.predict(
            last, previous, self.promotion(0), self.promotion(-WEEK)))

    @cb.function
    def promotion(self, first: int) -> float:
        """Share of promotion days in the week starting ``first`` days from now."""
        share = 0.0
        for i in range(WEEK):
            day = cb.now() + first + i + 0.5
            if day > 0:
                share += self.promo.at(day) / WEEK
        return share


class ShippedDrink(ForecastDrink):
    """The data feed counts what was shipped, so lost orders are invisible."""

    @cb.function
    def recorded(self) -> float:
        if self.lost.sample_count() == 0:
            return self.ordered
        return self.ordered - self.lost.sample_mean() * self.lost.sample_count()


class KnownDemand(ForecastDrink):
    """A benchmark that reads the true demand level. No planner can do this."""

    @cb.function
    def predict(self) -> float:
        level = 0.0
        for i in range(WEEK):
            level += self.trend.at(cb.now() + i + 0.5) / WEEK
        return level


class TrustForecast(Policy):
    """``MostUrgent``, with a separate trust in the forecast for each question."""

    start: cb.Param[float] = 4.5
    target: cb.Param[float] = 9.5
    trust_next: cb.Param[float] = 1.0       # which drink is next?
    trust_length: cb.Param[float] = 1.0     # how long is the run?

    @cb.function
    def cover(self, i: int, trust: float) -> float:
        drink = self.plant.drinks[i]
        return drink.cover() / (1.0 + trust * (drink.outlook - 1.0))

    @cb.function
    def next_drink(self) -> int:
        plant = self.plant
        if plant.running and self.cover(plant.setup, self.trust_length) < self.target:
            return plant.setup
        urgent = 0
        for i in range(len(plant.drinks)):
            if self.cover(i, self.trust_next) < self.cover(urgent, self.trust_next):
                urgent = i
        return urgent if self.cover(urgent, self.trust_next) < self.start else -1


def training_rows(demand, weeks, seed):
    """Features and next week's demand from a daily log of past orders."""
    rng = np.random.default_rng(seed)
    trend, promo = np.repeat(promotion_weeks(rng, weeks), WEEK, axis=0).T
    orders = [rng.integers(1, 2 * ORDER, size=n).sum()
              for n in rng.poisson(trend * demand / ORDER)]

    def weekly(values):
        return np.convolve(values, np.ones(WEEK) / WEEK, "valid")

    sales, promo = weekly(np.array(orders) / demand), weekly(promo)
    features = np.column_stack((sales[WEEK:-WEEK], sales[:-2 * WEEK],
                                promo[2 * WEEK:], promo[WEEK:-WEEK]))
    return features, sales[2 * WEEK:]


def fit(calendar=True):
    """One regression per drink, on three years of orders."""
    models = []
    for i, demand in enumerate(DEMAND):
        features, target = training_rows(demand, 156, seed=i)
        if not calendar:
            features[:, 2:] = 0.0
        models.append(LinearRegression().fit(features, target))
    return models


def error(models):
    """Mean absolute error on orders the models haven't seen."""
    errors = []
    for i, (model, demand) in enumerate(zip(models, DEMAND)):
        features, target = training_rows(demand, 2000, seed=50 + i)
        predicted = np.ones(len(target)) if model is None else model.predict(features)
        errors.append(np.abs(predicted - target).mean())
    return np.mean(errors)


def forecasting_plant(policy, models, drink=ForecastDrink):
    plant = bind(Plant(policy, drink), orders=ORDERS_VARIED)
    for d, model in zip(plant.drinks, models):
        weeks = inputs.generated(promotion_weeks, columns=("trend", "promo"), length=20)
        d.trend, d.promo = weeks["trend"], weeks["promo"]
        d.forecast = inputs.sklearn(model)
    return plant


def tune(plant, trust=None, *, replications=250, evaluations=None, workers=None):
    """Tune start and target, and the two trusts unless they are given."""
    policy = plant.policy
    policy.start = cb.decision(0.25, 15.0, step=0.25)
    policy.target = cb.decision(1.0, 25.0, step=0.25)
    if trust is None:
        policy.trust_next = cb.decision(0.0, 1.0, step=0.05)
        policy.trust_length = cb.decision(0.0, 1.0, step=0.05)
    else:
        policy.trust_next, policy.trust_length = trust
    cb.Optimization(plant, minimize=lambda results: results[plant].cost,
                    replications=replications, window=WINDOW, seed=11).run(
                        evaluations=evaluations or (300 if trust is None else 120),
                        workers=workers).apply()
    return policy


# Forecast, trusts to hold fixed (None tunes them), and the settings ``tune`` found:
# start, target, trust for the next drink, trust for the run length.
DESIGNS = {
    "No forecast": ("calendar", (0.0, 0.0), (7.25, 12.5, 0.0, 0.0)),
    "Orders, full trust": ("orders", (1.0, 1.0), (7.5, 11.25, 1.0, 1.0)),
    "Orders, tuned": ("orders", None, (7.0, 12.75, 0.4, 0.1)),
    "Calendar, full trust": ("calendar", (1.0, 1.0), (6.75, 9.75, 1.0, 1.0)),
    "  next drink only": ("calendar", (1.0, 0.0), (6.0, 10.75, 1.0, 0.0)),
    "  run length only": ("calendar", (0.0, 1.0), (6.5, 11.0, 0.0, 1.0)),
    "Calendar, tuned": ("calendar", None, (6.75, 11.25, 0.25, 0.2)),
    "Known demand, tuned": ("known", None, (5.75, 11.0, 0.9, 0.55)),
}


def study(replications=4000, *, search=False, workers=None):
    """Yield each design's policy and its results on the same quarters."""
    models = {"calendar": fit(), "orders": fit(calendar=False)}
    models["known"] = models["calendar"]        # not used by KnownDemand
    for name, (forecast, trust, settings) in DESIGNS.items():
        policy = TrustForecast()
        policy.start, policy.target, policy.trust_next, policy.trust_length = settings
        plant = forecasting_plant(policy, models[forecast],
                                  KnownDemand if forecast == "known" else ForecastDrink)
        if search:
            tune(plant, trust, workers=workers)
        yield name, policy, simulate(plant, replications, workers=workers)[plant]


def history(drink, *, seed, replications=1, weeks=152):
    """What each drink's data feed records while the plant runs without a forecast."""
    policy = TrustForecast()
    policy.start, policy.target, policy.trust_next, policy.trust_length = (7.25, 12.5, 0.0, 0.0)
    plant = forecasting_plant(policy, fit(), drink)
    for d, model in zip(plant.drinks, fit()):
        source = inputs.generated(promotion_weeks, columns=("trend", "promo"), length=160)
        d.trend, d.promo = source["trend"], source["promo"]
        d.forecast = inputs.sklearn(model, record=True)
    results = cb.Experiment(plant, replications=replications, seed=seed,
                            window=cb.Window(duration=7.0 * weeks)).run(on_failure="raise")
    rows = []
    for d in plant.drinks:
        nights = [np.array([call.features for call in results[d].forecast.requests(0, r)])
                  for r in range(replications)]
        rows.append((np.concatenate([x[2 * WEEK:-WEEK] for x in nights]),
                     np.concatenate([x[3 * WEEK:, 0] for x in nights])))
    return rows


def hidden_demand():
    """Mean forecast error, and forecast and demand in promotion weeks, for each feed."""
    truth = [orders for _, orders in history(ForecastDrink, seed=77, replications=10)]
    for name, drink in (("Orders", ForecastDrink), ("Shipments", ShippedDrink)):
        models = [LinearRegression().fit(*rows) for rows in history(drink, seed=5, replications=3)]
        tests = [features for features, _ in history(drink, seed=77, replications=10)]
        predicted = [model.predict(x) for model, x in zip(models, tests)]
        promoted = [x[:, 2] > 0.99 for x in tests]
        yield (name, np.mean([(p - y).mean() for p, y in zip(predicted, truth)]),
               np.mean([p[k].mean() for p, k in zip(predicted, promoted)]),
               np.mean([y[k].mean() for y, k in zip(truth, promoted)]))


def shifted(models, amount):
    """The same forecasts, all higher or lower by ``amount``."""
    models = copy.deepcopy(models)
    for model in models:
        model.intercept_ += amount
    return models


def checks(replications=2000):
    print(f"{'Trained on':<14}{'Mean error':>11}{'Promotion week: forecast':>26}{'real':>7}")
    for name, bias, forecast, real in hidden_demand():
        print(f"{name:<14}{bias:>+11.3f}{forecast:>26.2f}{real:>7.2f}")
    print(f"\n{'Forecast':<18}{'Abs. error':>11}{'Full trust':>12}{'Tuned trust':>13}")
    for amount in (0.0, -0.2, 0.2):
        models = shifted(fit(), amount)
        costs = []
        for design in ("Calendar, full trust", "Calendar, tuned"):
            policy = TrustForecast()
            policy.start, policy.target, policy.trust_next, policy.trust_length = (
                DESIGNS[design][2])
            plant = forecasting_plant(policy, models)
            costs.append(simulate(plant, replications)[plant].cost.mean()[0])
        name = "As fitted" if amount == 0 else f"{amount:+.0%} of the mean"
        print(f"{name:<18}{error(models):>11.3f}{costs[0]:>12,.0f}{costs[1]:>13,.0f}")


def main(search=False):
    print("Mean absolute error of next week's demand")
    for name, models in (("Always the mean", [None] * 5), ("Recent orders", fit(calendar=False)),
                         ("Orders and calendar", fit())):
        print(f"  {name:<20}{error(models):.3f}")
    print(f"\n{'':<22}{'Start':>6}{'Target':>7}{'Trust':>12}{'Lost':>6}{'Cost/week':>11}"
          f"{'vs none':>9}{'95% CI':>16}")
    base = None
    for name, policy, days in study(search=search):
        cost = days.cost.values[0]
        comparison = ""
        if base is None:
            base = cost
        else:
            change = cb.Samples(np.stack((base, cost))).compare(a=0, b=1)
            lower, upper = change.confidence_interval(0.95)
            comparison = f"{change.difference:>+9,.0f}{f'{lower:+,.0f} to {upper:+,.0f}':>16}"
        print(f"{name:<22}{policy.start:>6g}{policy.target:>7g}"
              f"{f'{policy.trust_next:.2f} / {policy.trust_length:.2f}':>12}"
              f"{days.lost.mean()[0]:>6.1f}{cost.mean():>11,.0f}{comparison}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="repeat the searches, about 5 minutes")
    parser.add_argument("--checks", action="store_true", help="test the data and the accuracy")
    arguments = parser.parse_args()
    if arguments.checks:
        checks()
    else:
        main(arguments.tune)
