"""Choose where a model's inputs get their values.

Use ``dist`` for native distributions, ``trace`` for fixed observations,
``generated`` for replication-specific paths and ``sklearn`` for predictions
from a fitted scikit-learn or LightGBM model during the trial.
"""

from . import dist
from .predictions import InputRequest, sklearn
from .scenarios import (
    BatchScenarioGenerator, ScenarioColumns, ScenarioGenerator, ScenarioSource, generated,
)
from .sources import (
    DEFAULT_MAX_LENGTH, DistributionSource, GeneratedRows, InputError, RowSource, Source,
    TraceSource, row_source, trace, trace_rng,
)

__all__ = [
    "dist", "trace", "generated", "sklearn",
    "InputRequest", "InputError",
    "BatchScenarioGenerator", "ScenarioColumns", "ScenarioGenerator", "ScenarioSource",
    "DEFAULT_MAX_LENGTH", "DistributionSource", "GeneratedRows", "RowSource",
    "Source", "TraceSource", "row_source", "trace_rng",
]
