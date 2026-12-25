"""Sampling and fitting recipes for the input modeling guides."""

from dataclasses import dataclass

import numpy as np

from cimba import inputs


# Each historical row describes one job. Preserve the association between
# service time and deadline by resampling the two columns together.
@dataclass
class JobSampler:
    history: np.ndarray

    def generate_batch(self, rngs, length):
        indices = np.stack([rng.integers(len(self.history), size=length) for rng in rngs])
        return self.history[indices]  # (replications, jobs, 2)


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
