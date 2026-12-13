"""Replication statistics for simulation outputs, with optional Student's t intervals."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any, overload

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin
from numpy.typing import ArrayLike

from cimba.features import missing


def _interval(count, mean, standard_error, confidence):
    if not isinstance(confidence, Real) or not 0 < float(confidence) < 1:
        raise ValueError("confidence must be strictly between 0 and 1")
    try:
        from scipy.special import stdtrit
    except ImportError as error:
        raise missing("stats", error) from error

    # Invert the lower tail to retain precision for confidence close to one.
    # A missing standard error propagates to both endpoints.
    df = np.maximum(count - 1, 1)
    if np.ndim(df) and df.size and np.all(df == df[0]):
        df = df[0]  # most experiments have the same count at every point
    margin = -stdtrit(df, (1.0 - float(confidence)) / 2.0) * standard_error
    return mean - margin, mean + margin


@dataclass(frozen=True, eq=False)
class SampleSummary:
    """One entry per design point. Unavailable statistics are NaN."""

    count: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    standard_error: np.ndarray

    def __post_init__(self):
        for values in (self.count, self.mean, self.std, self.standard_error):
            values.flags.writeable = False

    def confidence_interval(self, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Return lower and upper Student's t bounds for each point's mean."""
        return _interval(self.count, self.mean, self.standard_error, confidence)


@dataclass(frozen=True)
class PairedComparison:
    """Statistics of b minus a over matching, finite replications."""

    a: int
    b: int
    count: int
    difference: float
    std: float
    standard_error: float

    def confidence_interval(self, confidence: float = 0.95) -> tuple[float, float]:
        """Return Student's t bounds for the mean of the paired differences."""
        lower, upper = _interval(self.count, self.difference, self.standard_error, confidence)
        return float(lower), float(upper)


def _means(values: np.ndarray):
    """Keep the validity mask for the variance pass only when needed."""
    valid = np.isfinite(values)
    if values.shape[1] and valid.all():
        counts = np.full(len(values), values.shape[1], dtype=np.intp)
        return counts, values.mean(axis=1, dtype=np.float64), None
    counts = valid.sum(axis=1)
    total = values.sum(axis=1, dtype=np.float64, where=valid)
    means = np.full(len(values), np.nan)
    np.divide(total, counts, where=counts > 0, out=means)
    return counts, means, valid


def _summary(values: np.ndarray) -> SampleSummary:
    counts, means, valid = _means(values)
    # Center before squaring to avoid cancellation for tightly clustered data.
    if valid is None:
        residuals = values - means[:, None]
    else:
        residuals = np.zeros(values.shape, dtype=np.float64)
        np.subtract(values, means[:, None], out=residuals, where=valid)
    # Row-wise dot products avoid writing a second matrix of squares.
    squares = np.einsum("ij,ij->i", residuals, residuals)
    variance = np.full(len(values), np.nan)
    np.divide(squares, counts - 1, where=counts > 1, out=variance)
    std = np.sqrt(variance)
    return SampleSummary(counts, means, std, std / np.sqrt(np.maximum(counts, 1)))


@dataclass(frozen=True, eq=False)
class Samples(NDArrayOperatorsMixin):
    """One output with a row per design point and a column per replication."""

    values: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.values)
        if values.ndim != 2 or values.dtype.kind not in "biuf":
            raise ValueError("expected a real numeric (points, replications) array")
        if values.flags.writeable:
            values = values.view()
            values.flags.writeable = False
        object.__setattr__(self, "values", values)

    def __array__(self, dtype=None, copy=None):
        if copy:
            return np.array(self.values, dtype=dtype, copy=True)
        return np.asarray(self.values, dtype=dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = tuple(x.values if isinstance(x, Samples) else x for x in inputs)
        if "out" in kwargs:
            kwargs["out"] = tuple(x.values if isinstance(x, Samples) else x
                                  for x in kwargs["out"])
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getitem__(self, index):
        return self.values[index]

    @property
    def shape(self):
        return self.values.shape

    @overload
    def mean(self) -> np.ndarray: ...

    @overload
    def mean(self, *args: object, **kwargs: object) -> Any: ...

    def mean(self, *args, **kwargs):
        """With no arguments, average finite replications for each design point.

        Any argument delegates to NumPy. For example, ``mean(dtype=float)``
        averages the entire matrix and propagates NaNs. Use ``summary().mean``
        for the per-point means alongside counts and standard errors.
        """
        # np.mean and np.std call the object's method with axis, dtype and out.
        if args or kwargs:
            return self.values.mean(*args, **kwargs)
        return _means(self.values)[1]

    @overload
    def std(self) -> np.ndarray: ...

    @overload
    def std(self, *args: object, **kwargs: object) -> Any: ...

    def std(self, *args, **kwargs):
        """Return sample standard deviations. Explicit reductions follow NumPy."""
        if args or kwargs:
            return self.values.std(*args, **kwargs)
        return self.summary().std

    def quantile(self, q: ArrayLike) -> np.ndarray:
        """Return finite quantiles with design point on the last axis."""
        probabilities = np.asarray(q)
        if (probabilities.ndim > 1 or probabilities.dtype.kind not in "iuf"
                or not np.all((0 <= probabilities) & (probabilities <= 1))):
            raise ValueError("q must be a scalar or vector of probabilities between 0 and 1")
        if not self.values.size:
            return np.full((*probabilities.shape, len(self.values)), np.nan)

        # Sorting puts missing trials last. Compute NumPy's linear quantiles
        # for every row together, avoiding a Python call per design point.
        valid = np.isfinite(self.values)
        values = np.where(valid, self.values, np.nan).astype(np.float64, copy=False)
        values.sort(axis=1)
        last = np.maximum(valid.sum(axis=1) - 1, 0)
        position = probabilities.astype(np.float64, copy=False)[..., None] * last
        left = position.astype(np.intp)
        weight = position - left
        rows = np.arange(len(values))
        low = values[rows, left]
        high = values[rows, np.ceil(position).astype(np.intp)]
        return (1 - weight) * low + weight * high

    def summary(self) -> SampleSummary:
        """Count, mean, sample standard deviation and standard error per point."""
        return _summary(self.values)

    def compare(self, *, a: int, b: int) -> PairedComparison:
        """Compare two points, omitting a replication if either value is missing."""
        for index in (a, b):
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError("design point indices must be integers")
        with np.errstate(invalid="ignore", over="ignore"):
            differences = np.subtract(self.values[b], self.values[a], dtype=np.float64)
        summary = _summary(differences[None, :])
        return PairedComparison(int(a), int(b), int(summary.count[0]), float(summary.mean[0]),
                                float(summary.std[0]), float(summary.standard_error[0]))
