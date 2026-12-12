"""Deprecated in 0.12. Use Samples for statistics and external tools for diagnostics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast, overload
import warnings

import numpy as np
from numpy.typing import ArrayLike
from typing_extensions import deprecated

from cimba.features import missing
from cimba.inputs.sources import DistributionSource, RowSource, TraceSource, checked_array, trace_rng
from cimba.inputs.bootstrap import JointMembers
from cimba.inputs.scenarios import ScenarioColumns, ScenarioSource
from cimba.results import Samples
from cimba.results.intervals import Comparison, Summary, paired_interval, summary_interval

__all__ = ["Summary", "Comparison", "InputCheck", "JointInputCheck",
           "summary", "compare", "check_input"]


warnings.warn(
    "cimba.analysis is deprecated in 0.12 and will be removed in 0.13. "
    "Use Samples methods for simulation statistics and external tools for input diagnostics.",
    DeprecationWarning, stacklevel=2,
)


@deprecated("analysis.summary will be removed in 0.13. Use samples.summary().")
def summary(samples: Samples | ArrayLike, *, confidence: float = 0.95) -> Summary:
    data = samples if isinstance(samples, Samples) else Samples(np.asarray(samples))
    return summary_interval(data.summary(), confidence)


@deprecated("analysis.compare will be removed in 0.13. Use samples.compare(a=..., b=...).")
def compare(samples: Samples | ArrayLike, *, a: int, b: int,
            confidence: float = 0.95) -> Comparison:
    data = samples if isinstance(samples, Samples) else Samples(np.asarray(samples))
    return paired_interval(data.compare(a=a, b=b), confidence)


@deprecated("InputCheck will be removed in 0.13. Use external diagnostics.", category=None)
@dataclass(frozen=True)
class InputCheck:
    reference_mean: float
    generated_mean: float
    reference_variance: float
    generated_variance: float
    reference_quantiles: tuple[float, ...]
    generated_quantiles: tuple[float, ...]
    reference_acf: tuple[float, ...]
    generated_acf: tuple[float, ...]
    reference_pacf: tuple[float, ...]
    generated_pacf: tuple[float, ...]
    ks_statistic: float
    ks_pvalue: float


@deprecated("JointInputCheck will be removed in 0.13. Use external diagnostics.", category=None)
@dataclass(frozen=True)
class JointInputCheck:
    keys: tuple
    members: tuple[InputCheck, ...]
    reference_correlation: np.ndarray
    generated_correlation: np.ndarray

    def __post_init__(self):
        self.reference_correlation.flags.writeable = False
        self.generated_correlation.flags.writeable = False


@overload
def check_input(source: JointMembers | ScenarioColumns, *, reference: ArrayLike | Mapping,
                n: int = 4096, seed: int = 0, lags: int = 10) -> JointInputCheck: ...


@overload
def check_input(source: RowSource | TraceSource | DistributionSource,
                *, reference: ArrayLike | Mapping, n: int = 4096,
                seed: int = 0, lags: int = 10) -> InputCheck: ...


@deprecated("analysis.check_input will be removed in 0.13. Check generated samples externally.")
def check_input(source: RowSource | TraceSource | DistributionSource | JointMembers | ScenarioColumns,
                *, reference: ArrayLike | Mapping, n: int = 4096,
                seed: int = 0, lags: int = 10) -> InputCheck | JointInputCheck:
    if isinstance(source, (JointMembers, ScenarioColumns)):
        keys = tuple(source)
        if isinstance(reference, Mapping):
            if set(reference) != set(keys):
                raise ValueError("joint reference keys must match the source")
            columns = [np.asarray(reference[key], dtype=np.float64)
                       for key in keys]
            if any(column.ndim != 1 for column in columns):
                raise ValueError("joint reference columns must be 1-D")
            history_matrix = np.column_stack(columns)
        else:
            history_matrix = np.asarray(reference, dtype=np.float64)
        if (history_matrix.ndim != 2 or
            history_matrix.shape[1] != len(keys) or
            history_matrix.shape[0] < 2 or
            not np.isfinite(history_matrix).all()):
            raise ValueError("joint reference must have finite rows and one column per member")
        if n < 2 or lags < 0:
            raise ValueError("n must be >= 2 and lags nonnegative")
        generated_matrix = source._sample(seed, n)
        if len(generated_matrix) < 2:
            raise ValueError("check_input needs at least two generated observations")
        members = tuple(_check_values(history_matrix[:, i], generated_matrix[:, i], lags)
                        for i in range(len(keys)))
        return JointInputCheck(
            keys, members,
            np.atleast_2d(np.corrcoef(history_matrix, rowvar=False)),
            np.atleast_2d(np.corrcoef(generated_matrix, rowvar=False)))
    history = np.asarray(reference, dtype=np.float64)
    if history.ndim != 1 or history.size < 2 or not np.isfinite(history).all():
        raise ValueError("reference must be a finite 1-D series with at least two values")
    if n < 2 or lags < 0:
        raise ValueError("n must be >= 2 and lags nonnegative")
    if isinstance(source, TraceSource):
        source.verify()
        generated = source.values
    elif isinstance(source, RowSource):
        length = min(n, source.max_length) if source.max_length is not None else n
        if isinstance(source, ScenarioSource) and source.length_hint is not None:
            length = source.length_hint
        rows = source.generate([trace_rng(seed, source.tag or "check_input")], length)
        generated = checked_array(rows, (1, length), "check_input")[0, :n]
    elif isinstance(source, DistributionSource):
        from cimba.experiments.inputs import distribution_spec
        generated = distribution_spec(source, "check_input").replay(int(seed), n)
    else:
        raise TypeError("expected an input source or a joint scenario")
    generated = np.asarray(generated, dtype=np.float64)
    if generated.size < 2:
        raise ValueError("check_input needs at least two generated observations")
    return _check_values(history, generated, lags)


def _check_values(history: np.ndarray, generated: np.ndarray, lags: int) -> InputCheck:
    quantiles = [0.05, 0.25, 0.5, 0.75, 0.95]
    nlags = min(lags, len(history) - 1, len(generated) - 1)
    pacf_lags = min(nlags, max(0, len(history) // 2 - 1),
                    max(0, len(generated) // 2 - 1))
    try:
        from scipy import stats
        from statsmodels.tsa.stattools import acf, pacf
    except ImportError as error:
        raise missing("analysis", error) from error
    ks = cast(Any, stats.ks_2samp(history, generated))
    return InputCheck(
        float(history.mean()), float(generated.mean()),
        float(history.var(ddof=1)), float(generated.var(ddof=1)),
        tuple(np.quantile(history, quantiles).tolist()),
        tuple(np.quantile(generated, quantiles).tolist()),
        tuple(np.asarray(acf(history, nlags=nlags, fft=True)).tolist()),
        tuple(np.asarray(acf(generated, nlags=nlags, fft=True)).tolist()),
        tuple(np.asarray(pacf(history, nlags=pacf_lags, method="ywm")).tolist()),
        tuple(np.asarray(pacf(generated, nlags=pacf_lags, method="ywm")).tolist()),
        float(ks.statistic), float(ks.pvalue),
    )
