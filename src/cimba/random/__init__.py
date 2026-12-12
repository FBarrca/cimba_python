"""Random draws for compiled model callbacks and their Numba helpers."""

from collections.abc import Iterable

_MODEL_ONLY = (
    "cimba.random draws require a compiled model callback. "
    "Use Experiment(model, seed=...) for reproducibility; "
    "use numpy.random.default_rng() outside models."
)


def uniform(min: float = 0.0, max: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def triangular(min: float, mode: float, max: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def normal(mu: float = 0.0, sigma: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def lognormal(m: float, s: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def logistic(m: float, s: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def cauchy(mode: float, scale: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def exponential(mean: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def erlang(k: int, mean: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def hypoexponential(means: Iterable[float]) -> float:
    raise RuntimeError(_MODEL_ONLY)


def hyperexponential(means: Iterable[float], probabilities: Iterable[float]) -> float:
    raise RuntimeError(_MODEL_ONLY)


def gamma(shape: float, scale: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def beta(a: float, b: float, min: float = 0.0, max: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def pert(min: float, mode: float, max: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def pert_mod(min: float, mode: float, max: float, lambda_: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def weibull(shape: float, scale: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def pareto(shape: float, mode: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def chi_squared(k: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def f_dist(a: float, b: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def student_t(v: float, m: float = 0.0, s: float = 1.0) -> float:
    raise RuntimeError(_MODEL_ONLY)


def rayleigh(s: float) -> float:
    raise RuntimeError(_MODEL_ONLY)


def dice(min: int, max: int) -> int:
    raise RuntimeError(_MODEL_ONLY)


def bernoulli(p: float) -> bool:
    raise RuntimeError(_MODEL_ONLY)


def geometric(p: float) -> int:
    raise RuntimeError(_MODEL_ONLY)


def binomial(n: int, p: float) -> int:
    raise RuntimeError(_MODEL_ONLY)


def negative_binomial(m: int, p: float) -> int:
    raise RuntimeError(_MODEL_ONLY)


def poisson(r: float) -> int:
    raise RuntimeError(_MODEL_ONLY)


def categorical(probabilities: Iterable[float]) -> int:
    raise RuntimeError(_MODEL_ONLY)


__all__ = [
    "bernoulli",
    "beta",
    "binomial",
    "categorical",
    "cauchy",
    "chi_squared",
    "dice",
    "erlang",
    "exponential",
    "f_dist",
    "gamma",
    "geometric",
    "hyperexponential",
    "hypoexponential",
    "logistic",
    "lognormal",
    "negative_binomial",
    "normal",
    "pareto",
    "pert",
    "pert_mod",
    "poisson",
    "rayleigh",
    "student_t",
    "triangular",
    "uniform",
    "weibull",
]
