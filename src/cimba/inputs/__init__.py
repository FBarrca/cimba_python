"""Choose where a model's inputs get their values.

Use ``dist`` to sample a distribution, ``trace`` to replay data or ``bootstrap``
to resample it. Use ``generated`` for paths produced by your own code before
the trial. For predictions using the running model's state, bind a fitted
estimator with ``sklearn`` or an exported graph with ``onnx``.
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
