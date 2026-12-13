"""Simulate two work orders and replay one replication with fixed input traces.

Run with `python -m tutorial.input_scenarios`. Add `--fitting` to run the
optional SciPy and statsmodels examples. All fitting happens before a run.
"""

import argparse
from dataclasses import dataclass

import numpy as np

import cimba as cb
from cimba import inputs


# Each historical row describes one job. Preserve the association between
# service time and deadline by resampling the two columns together.
@dataclass
class JobSampler:
    history: np.ndarray

    def generate_batch(self, rngs, length):
        indices = np.stack([rng.integers(len(self.history), size=length) for rng in rngs])
        return self.history[indices]  # (replications, jobs, 2)


class Desk(cb.Model):
    work: cb.IndexedInput[float] = cb.IndexedInput(size=12)
    due: cb.IndexedInput[float] = cb.IndexedInput(size=12)
    reverse: cb.Param[bool] = False
    late: cb.Output[int] = 0

    @cb.process
    def serve(self):
        for i in range(12):
            job = 11 - i if self.reverse else i
            cb.hold(self.work[job])
            if cb.now() > self.due[job]:
                self.late += 1


def compare_orders():
    jobs = np.array([[1, 4], [3, 10], [4, 12], [8, 24], [5, 14]], dtype=float)
    panel = inputs.generated(JobSampler(jobs), columns=("work", "due"), tag="jobs",
                             record=True, metadata={"dataset": "example jobs v1"})
    desk = Desk()
    desk.work, desk.due = panel["work"], panel["due"]
    desk.reverse = cb.sweep(False, True)
    results = cb.Experiment(desk, seed=71, replications=32).run(on_failure="raise")
    out = results[desk]

    # Reuse the same jobs with a different seed. Both policies read every job.
    rerun = Desk()
    rerun.work = out.work.realization(0, 3)
    rerun.due = out.due.realization(0, 3)
    rerun.reverse = True
    replay = cb.Experiment(rerun, seed=9).run(on_failure="raise")
    assert replay[rerun].late[0, 0] == out.late[1, 3]
    return out


def job_correlation(out):
    """Check dependence on the actual inputs, counting each shared job once."""
    jobs = np.concatenate([
        np.column_stack((out.work.prefix(0, rep), out.due.prefix(0, rep)))
        for rep in range(out.late.shape[1])
    ])
    return np.corrcoef(jobs, rowvar=False)[0, 1]


# A forecast provider can be a spreadsheet, a trained estimator or a service
# queried before the experiment. Keep the forecast and errors in the same units.
@dataclass
class Forecast:
    baseline: np.ndarray
    residuals: np.ndarray

    def generate(self, rng, length):
        if length > len(self.baseline):
            raise ValueError("the requested horizon exceeds the forecast")
        return self.baseline[:length] + rng.choice(self.residuals, size=length)


class Week(cb.Model):
    demand: cb.Series[float] = cb.Series(step=1)
    total: cb.Output[float] = 0.0

    @cb.process
    def observe(self):
        for day in range(7):
            self.total += self.demand.now()
            cb.hold(1)


def compare_sources():
    history = np.array([14, 11, 12, 9, 15, 20, 17], dtype=float)
    baseline = np.array([12, 12, 12, 10, 15, 18, 19], dtype=float)
    forecast = Forecast(baseline, np.array([-2, -1, 0, 1, 2]))

    def demand(rng, n):
        return rng.choice(history, size=n)

    shop = Week()
    shop.demand = cb.sweep(
        inputs.trace(history), inputs.generated(demand),
        inputs.dist.poisson(mean=history.mean()),
        inputs.generated(forecast, tag="next-week", metadata={"as_of": "week 8"}),
    )
    study = cb.Experiment(shop, window=cb.Window(duration=7), seed=8, replications=32)
    return study.run(on_failure="raise")[shop]


# Migration recipes. Keep model choices and estimated parameters in application
# code. These small examples make their statistical assumptions explicit.
@dataclass
class Blocks:
    history: np.ndarray
    block: int
    circular: bool = False

    def generate(self, rng, length):
        n = len(self.history)
        if not 1 <= self.block <= n:
            raise ValueError("invalid block length")
        limit = n if self.circular else n - self.block + 1
        starts = rng.integers(limit, size=(length + self.block - 1) // self.block)
        indices = (starts[:, None] + np.arange(self.block)).ravel()[:length]
        return self.history[indices % n]


@dataclass
class Wild:
    baseline: np.ndarray
    residuals: np.ndarray

    def generate(self, rng, length):
        # Keep each residual at its original time and randomize its sign.
        signs = 2 * rng.integers(2, size=length) - 1
        return self.baseline[:length] + signs * self.residuals[:length]


class Intermittent:
    """Resample positive demand sizes using a two-state occurrence model."""

    def __init__(self, history):
        occurs = history > 0
        self.sizes = history[occurs]
        if not self.sizes.size or np.any(history < 0):
            raise ValueError("provide nonnegative demand with at least one sale")
        self.last = bool(occurs[-1])
        self.probability = []
        for state in (False, True):
            following = occurs[1:][occurs[:-1] == state]
            self.probability.append((following.sum() + 1) / (len(following) + 2))

    def generate(self, rng, length):
        sold = self.last
        demand = np.zeros(length)
        for t in range(length):
            sold = rng.random() < self.probability[int(sold)]
            if sold:
                demand[t] = rng.choice(self.sizes)
        return demand


def gamma_service(history):
    from scipy.stats import gamma

    shape, _, scale = gamma.fit(history, floc=0)
    return inputs.dist.gamma(shape=shape, scale=scale, tag="service")


def seasonal(history, period, horizon):
    from statsmodels.tsa.seasonal import STL

    fit = STL(history, period=period, robust=True).fit()
    # Hold the last trend level and repeat the final seasonal cycle.
    baseline = fit.trend[-1] + np.resize(fit.seasonal[-period:], horizon)
    return Forecast(baseline, fit.resid - fit.resid.mean())


class Autoregression:
    """Forecast an AR(1) from the last observation with resampled innovations."""

    def __init__(self, history):
        from statsmodels.tsa.ar_model import AutoReg

        fit = AutoReg(history, lags=1, trend="c").fit()
        self.intercept, self.phi = fit.params
        self.noise = fit.resid - fit.resid.mean()
        self.last = history[-1]

    def generate(self, rng, length):
        previous = self.last
        draws = np.empty(length)
        for t, error in enumerate(rng.choice(self.noise, size=length)):
            previous = self.intercept + self.phi * previous + error
            draws[t] = previous
        return draws


def fitted_examples():
    t = np.arange(70)
    history = 15 + np.sin(2 * np.pi * t / 7) + np.random.default_rng(42).normal(size=len(t))
    shop = Week()
    shop.demand = cb.sweep(
        gamma_service(history),
        inputs.generated(seasonal(history, period=7, horizon=7), tag="seasonal"),
        inputs.generated(Autoregression(history), tag="ar1"),
    )
    return cb.Experiment(shop, replications=32, window=cb.Window(duration=7),
                         seed=4).run(on_failure="raise")[shop]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fitting", action="store_true", help="also use SciPy and statsmodels")
    args = parser.parse_args()
    orders = compare_orders()
    print("Correlation between work and deadline", job_correlation(orders))
    print("Mean late jobs in forward and reverse order", orders.late.mean())
    print("Paired change in late jobs", orders.late.compare(a=0, b=1))
    print("Weekly totals from replay, IID, Poisson and forecast",
          compare_sources().total.mean())
    if args.fitting:
        print("Weekly totals from gamma, seasonal and AR(1) models",
              fitted_examples().total.mean())
