"""Sources for model inputs: distributions, recordings, resampling and external scenarios.

Use ``generated`` for paths drawn in advance. For predictions based on
current simulation state, use ``sklearn`` with a fitted estimator or ``onnx``
with an exported graph. The deprecated ``fit`` and AR/seasonal helpers in ``fitted`` load
the analysis extra on demand.
"""

from . import bootstrap, dist, fitted
from .fit import FitResult, fit
from .predictions import InputRequest, onnx, sklearn
from .scenarios import (
    BatchScenarioGenerator, ScenarioColumns, ScenarioGenerator, ScenarioSource, generated,
)
from .sources import (
    DEFAULT_MAX_LENGTH, DistributionSource, GeneratedRows, InputError, RowSource, Source,
    TraceSource, row_source, trace, trace_rng,
)

__all__ = [
    "InputRequest", "onnx", "sklearn",
    "BatchScenarioGenerator", "ScenarioColumns", "ScenarioGenerator", "ScenarioSource", "generated",
    "DEFAULT_MAX_LENGTH", "DistributionSource", "FitResult", "GeneratedRows", "InputError", "RowSource",
    "Source", "TraceSource", "bootstrap", "dist", "fitted",
    "fit", "row_source", "trace", "trace_rng",
]
