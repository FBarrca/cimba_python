"""Parametric sources drawn in the native trial on per-input streams."""

from __future__ import annotations

from collections.abc import Iterable
from math import fsum, isfinite

import numpy as np

from cimba.modeling import Sweep
from .sources import DistributionSource, InputError


_NUMERIC = (int, float, np.integer, np.floating)


def _number(method: str, name: str, value: object) -> int | float:
    if not isinstance(value, _NUMERIC):
        raise InputError(f"{method}: {name} must be numeric")
    try:
        if isfinite(float(value)):
            return int(value) if isinstance(value, (int, np.integer)) else float(value)
    except OverflowError:
        pass
    raise InputError(f"{method}: {name} must be finite")


def _integer(method: str, name: str, value: object) -> None:
    if isinstance(value, Sweep):
        return
    number = _number(method, name, value)
    if int(number) != number or abs(number) > 2**53:
        raise InputError(f"{method}: {name} must be an exactly representable integer")


def _source(method: str, *, tag: str | None = None,
            **parameters: object) -> DistributionSource:
    for key, value in parameters.items():
        if isinstance(value, Sweep):
            continue
        parameters[key] = _number(method, key, value)
    return DistributionSource(method, tuple(parameters.items()), tag=tag)


def _means(method: str, means: Iterable[int | float]) -> tuple[int | float, ...]:
    values = tuple(_number(method, "means", value) for value in means)
    if not values or min(values) <= 0:
        raise InputError(f"{method}: means must be positive finite numbers")
    return values


def _probabilities(method: str, probabilities: Iterable[int | float],
                   count: int) -> tuple[int | float, ...]:
    weights = tuple(_number(method, "probabilities", value) for value in probabilities)
    if not weights or len(weights) != count:
        raise InputError(f"{method}: expected {count} probabilities for a non-empty source")
    if any(not 0 <= weight <= 1 for weight in weights) or abs(fsum(weights) - 1.0) > 1e-9:
        raise InputError(f"{method}: probabilities must be nonnegative and sum to one")
    return weights


def exponential(*, mean: object, tag: str | None = None) -> DistributionSource:
    if isinstance(mean, _NUMERIC) and mean <= 0:
        raise InputError("exponential: mean must be positive")
    return _source("exponential", mean=mean, tag=tag)


def normal(*, mean: object = 0.0, sd: object = 1.0,
           tag: str | None = None) -> DistributionSource:
    if isinstance(sd, _NUMERIC) and sd <= 0:
        raise InputError("normal: sd must be positive")
    return _source("normal", mean=mean, sd=sd, tag=tag)


def gamma(*, shape: object, scale: object = 1.0, tag: str | None = None) -> DistributionSource:
    if isinstance(shape, _NUMERIC) and shape <= 0:
        raise InputError("gamma: shape must be positive")
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("gamma: scale must be positive")
    return _source("gamma", shape=shape, scale=scale, tag=tag)


def lognormal(*, mean: object = 0.0, sigma: object = 1.0,
              tag: str | None = None) -> DistributionSource:
    if isinstance(sigma, _NUMERIC) and sigma <= 0:
        raise InputError("lognormal: sigma must be positive")
    return _source("lognormal", mean=mean, sigma=sigma, tag=tag)


def weibull(*, shape: object, scale: object = 1.0, tag: str | None = None) -> DistributionSource:
    if isinstance(shape, _NUMERIC) and shape <= 0:
        raise InputError("weibull: shape must be positive")
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("weibull: scale must be positive")
    return _source("weibull", shape=shape, scale=scale, tag=tag)


def poisson(*, mean: object, tag: str | None = None) -> DistributionSource:
    if isinstance(mean, _NUMERIC) and mean < 0:
        raise InputError("poisson: mean must be nonnegative")
    return _source("poisson", mean=mean, tag=tag)


def triangular(*, low: object, mode: object, high: object,
               tag: str | None = None) -> DistributionSource:
    if (isinstance(low, _NUMERIC) and isinstance(mode, _NUMERIC)
            and isinstance(high, _NUMERIC)):
        if not low <= mode <= high or low == high:
            raise InputError("triangular: require low <= mode <= high and low < high")
    return _source("triangular", low=low, mode=mode, high=high, tag=tag)


def pert(*, low: object, mode: object, high: object, tag: str | None = None) -> DistributionSource:
    if (isinstance(low, _NUMERIC) and isinstance(mode, _NUMERIC)
            and isinstance(high, _NUMERIC)):
        if not low <= mode <= high or low == high:
            raise InputError("pert: require low <= mode <= high and low < high")
    return _source("pert", low=low, mode=mode, high=high, tag=tag)


def categorical(values: Iterable[int | float], probabilities: Iterable[int | float],
                *, tag: str | None = None) -> DistributionSource:
    choices = tuple(_number("categorical", "values", value) for value in values)
    weights = _probabilities("categorical", probabilities, len(choices))
    return DistributionSource("categorical", (("values", choices), ("probabilities", weights)),
                              tag=tag)


def uniform(*, low: object = 0.0, high: object = 1.0,
            tag: str | None = None) -> DistributionSource:
    if isinstance(low, _NUMERIC) and isinstance(high, _NUMERIC) and low >= high:
        raise InputError("uniform: low must be less than high")
    return _source("uniform", low=low, high=high, tag=tag)


def logistic(*, mean: object = 0.0, scale: object = 1.0,
             tag: str | None = None) -> DistributionSource:
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("logistic: scale must be positive")
    return _source("logistic", mean=mean, scale=scale, tag=tag)


def cauchy(*, mode: object = 0.0, scale: object = 1.0,
           tag: str | None = None) -> DistributionSource:
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("cauchy: scale must be positive")
    return _source("cauchy", mode=mode, scale=scale, tag=tag)


def erlang(*, k: object, mean: object, tag: str | None = None) -> DistributionSource:
    _integer("erlang", "k", k)
    if isinstance(k, _NUMERIC) and k < 1:
        raise InputError("erlang: k must be a positive integer")
    if isinstance(mean, _NUMERIC) and mean <= 0:
        raise InputError("erlang: mean must be positive")
    return _source("erlang", k=k, mean=mean, tag=tag)


def beta(*, a: object, b: object, low: object = 0.0,
         high: object = 1.0, tag: str | None = None) -> DistributionSource:
    if any(isinstance(x, _NUMERIC) and x <= 0 for x in (a, b)):
        raise InputError("beta: a and b must be positive")
    if isinstance(low, _NUMERIC) and isinstance(high, _NUMERIC) and low >= high:
        raise InputError("beta: low must be less than high")
    return _source("beta", a=a, b=b, low=low, high=high, tag=tag)


def pert_mod(*, low: object, mode: object, high: object,
             weight: object, tag: str | None = None) -> DistributionSource:
    if (isinstance(low, _NUMERIC) and isinstance(mode, _NUMERIC)
            and isinstance(high, _NUMERIC)):
        if not low <= mode <= high or low == high:
            raise InputError("pert_mod: require low <= mode <= high and low < high")
    if isinstance(weight, _NUMERIC) and weight <= 0:
        raise InputError("pert_mod: weight must be positive")
    return _source("pert_mod", low=low, mode=mode, high=high, weight=weight, tag=tag)


def rayleigh(*, scale: object, tag: str | None = None) -> DistributionSource:
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("rayleigh: scale must be positive")
    return _source("rayleigh", scale=scale, tag=tag)


def bernoulli(*, p: object, tag: str | None = None) -> DistributionSource:
    if isinstance(p, _NUMERIC) and not 0 <= p <= 1:
        raise InputError("bernoulli: p must be in [0, 1]")
    return _source("bernoulli", p=p, tag=tag)


def geometric(*, p: object, tag: str | None = None) -> DistributionSource:
    if isinstance(p, _NUMERIC) and not 0 < p <= 1:
        raise InputError("geometric: p must be in (0, 1]")
    return _source("geometric", p=p, tag=tag)


def binomial(*, n: object, p: object, tag: str | None = None) -> DistributionSource:
    _integer("binomial", "n", n)
    if isinstance(n, _NUMERIC) and n < 0:
        raise InputError("binomial: n must be a nonnegative integer")
    if isinstance(p, _NUMERIC) and not 0 <= p <= 1:
        raise InputError("binomial: p must be in [0, 1]")
    return _source("binomial", n=n, p=p, tag=tag)


def negative_binomial(*, successes: object, p: object,
                      tag: str | None = None) -> DistributionSource:
    _integer("negative_binomial", "successes", successes)
    if isinstance(successes, _NUMERIC) and successes < 1:
        raise InputError("negative_binomial: successes must be a positive integer")
    if isinstance(p, _NUMERIC) and not 0 < p <= 1:
        raise InputError("negative_binomial: p must be in (0, 1]")
    return _source("negative_binomial", successes=successes, p=p, tag=tag)


def pareto(*, shape: object, mode: object = 1.0, tag: str | None = None) -> DistributionSource:
    if any(isinstance(x, _NUMERIC) and x <= 0 for x in (shape, mode)):
        raise InputError("pareto: shape and mode must be positive")
    return _source("pareto", shape=shape, mode=mode, tag=tag)


def chi_squared(*, df: object, tag: str | None = None) -> DistributionSource:
    if isinstance(df, _NUMERIC) and df <= 0:
        raise InputError("chi_squared: df must be positive")
    return _source("chi_squared", df=df, tag=tag)


def f_dist(*, df1: object, df2: object, tag: str | None = None) -> DistributionSource:
    if any(isinstance(x, _NUMERIC) and x <= 0 for x in (df1, df2)):
        raise InputError("f_dist: degrees of freedom must be positive")
    return _source("f_dist", df1=df1, df2=df2, tag=tag)


def student_t(*, df: object, mean: object = 0.0,
              scale: object = 1.0, tag: str | None = None) -> DistributionSource:
    if isinstance(df, _NUMERIC) and df <= 0:
        raise InputError("student_t: df must be positive")
    if isinstance(scale, _NUMERIC) and scale <= 0:
        raise InputError("student_t: scale must be positive")
    return _source("student_t", df=df, mean=mean, scale=scale, tag=tag)


def dice(*, low: object, high: object, tag: str | None = None) -> DistributionSource:
    _integer("dice", "low", low)
    _integer("dice", "high", high)
    if isinstance(low, _NUMERIC) and isinstance(high, _NUMERIC) and low > high:
        raise InputError("dice: require integer low <= high")
    return _source("dice", low=low, high=high, tag=tag)


def hypoexponential(means: Iterable[int | float], *, tag: str | None = None) -> DistributionSource:
    values = _means("hypoexponential", means)
    return DistributionSource("hypoexponential", (("means", values),), tag=tag)


def hyperexponential(means: Iterable[int | float], probabilities: Iterable[int | float],
                     *, tag: str | None = None) -> DistributionSource:
    values = _means("hyperexponential", means)
    weights = _probabilities("hyperexponential", probabilities, len(values))
    return DistributionSource("hyperexponential", (("means", values), ("probabilities", weights)),
                              tag=tag)
