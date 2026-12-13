"""Predictions from an ONNX graph on features supplied by a running trial, and their recordings."""

from __future__ import annotations

import struct
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cimba.engine.abi import PREDICTION, EstimatorKind, InputElement
from cimba.modeling import Input
from .sources import InputError, TraceSource

if TYPE_CHECKING:
    from cimba.engine.onnx import Model

_FEATURE_CODES = bytes(InputElement)
_OUTPUT_CODES = (InputElement.FLOAT, InputElement.INT, InputElement.BOOL)
_DOUBLE = np.dtype(np.float64).itemsize


@dataclass(frozen=True)
class InputRequest:
    """One recorded prediction, in simulation order."""

    time: float
    operation: Literal["predict", "predict_into", "predict_proba"]
    features: tuple[float | int | bool, ...]
    values: tuple[float, ...]
    spawn: int


def _entries(log: bytes):
    """Yield the header, output bytes and bounds of each packed feature row."""
    offset = 0
    while offset < len(log):
        start = offset + PREDICTION.itemsize
        if start > len(log):
            raise InputError("truncated prediction header")
        time, spawn, width, probabilities, element, columns, size = np.frombuffer(
            log, PREDICTION, count=1, offset=offset).item()
        end = start + (1 if width < 0 else width) * _DOUBLE
        offset += size
        if (width < -1 or width == 0 or element not in _OUTPUT_CODES
                or probabilities not in (0, 1)
                or (probabilities and (width < 0 or element != InputElement.FLOAT))
                or end + 2 * columns > offset or offset > len(log)):
            raise InputError("invalid prediction recording")
        yield (time, spawn, width, probabilities, columns), log[start:end], (end, offset)


def decode(log: bytes) -> tuple[InputRequest, ...]:
    """Decode all requests, including exact integer and boolean features."""
    calls = []
    for (time, spawn, width, probabilities, columns), output, (start, end) in _entries(log):
        stop = start + columns
        codes = log[start:stop]
        fmt = b"=" + codes
        if codes.strip(_FEATURE_CODES) or struct.calcsize(fmt) > end - stop:
            raise InputError("invalid recorded prediction features")
        features = struct.unpack_from(fmt, log, stop)
        values = struct.unpack(f"={len(output) // _DOUBLE}d", output)
        if width < 0:
            operation = "predict"
        elif probabilities:
            operation = "predict_proba"
        else:
            operation = "predict_into"
        calls.append(InputRequest(time, operation, features, values, spawn))
    return tuple(calls)


def read_outputs(log: bytes) -> tuple[np.ndarray, int]:
    """Read values and count requests without unpacking any features."""
    rows = [output for _, output, _ in _entries(log)]
    return np.frombuffer(b"".join(rows), dtype=np.float64), len(rows)


@dataclass(frozen=True, eq=False)
class PredictionTrace(TraceSource):
    """A recorded realization. Replay checks each request against the log."""

    log: bytes = field(default=b"", repr=False)
    request_count: int = 0

    @classmethod
    def from_log(cls, log: bytes) -> PredictionTrace:
        values, count = read_outputs(log)
        return cls(values, sha256(log).hexdigest(), partial=True, log=log, request_count=count)

    @property
    def calls(self) -> tuple[InputRequest, ...]:
        return decode(self.log)

    def describe(self) -> dict[str, Any]:
        return {**super().describe(), "method": "prediction.trace", "requests": self.request_count}

    def verify(self) -> None:
        if sha256(self.log).hexdigest() != self.fingerprint:
            raise InputError("recorded predictions changed after construction")


@dataclass(frozen=True, eq=False)
class OnnxSource(Input[Any]):
    """A fixed ONNX graph and its provenance."""

    _model: Model = field(repr=False)
    fingerprint: str
    output: str | None
    sessions: int | None
    metadata: dict[str, Any]
    record: bool
    on_exhausted = "fail"

    @property
    def onnx_bytes(self) -> bytes:
        """The serialized graph used by the workers, ready to save or inspect."""
        return self._model.graph

    def describe(self) -> dict[str, Any]:
        return {
            "version": 1, "method": "onnx", "features": self._model.features,
            "output": self.output, "sessions": self.sessions, "sha256": self.fingerprint,
            "metadata": deepcopy(self.metadata), "record": self.record,
        }


def onnx(model, *, output: str | None = None, sessions: int | None = None,
         metadata: Mapping[str, Any] | None = None, record: bool = False) -> OnnxSource:
    """Bind a self-contained ONNX graph to a prediction input.

    Pass a ModelProto, serialized bytes or a file path. Each worker supplies
    one row of numeric features to the CPU runtime. Use ``predict`` for a single
    value, ``predict_into`` for a vector or ``predict_proba`` for class probabilities.
    Choose ``output`` for a graph with several outputs. Set ``sessions`` to limit
    how many copies of the graph are loaded.
    """
    return _bind(model, output, sessions, metadata, record, EstimatorKind.GRAPH)


def _bind(model, output, sessions, metadata, record, kind, names=(), classes=None):
    if output is not None and (not isinstance(output, str) or not output or "\0" in output):
        raise InputError("output must be a nonempty ONNX output name")
    if sessions is not None and (type(sessions) is not int or sessions < 1):
        raise InputError("sessions must be a positive integer")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise InputError("metadata must be a mapping")
    if not isinstance(record, bool):
        raise InputError("record must be a boolean")
    if isinstance(model, (str, PathLike)):
        model = Path(model).read_bytes()
    elif callable(getattr(model, "SerializeToString", None)):
        model = model.SerializeToString()
    if not isinstance(model, bytes) or not model:
        raise InputError("onnx expects an ONNX ModelProto, serialized bytes or a file path")

    from cimba.engine.onnx import Model

    # Keep training order when the estimator is discarded. User-supplied
    # display labels take precedence in provenance, including for boolean classes.
    metadata = deepcopy(dict(metadata or {}))
    if classes is not None:
        metadata.setdefault("classes", tuple(classes.tolist() if isinstance(classes, np.ndarray)
                                             else classes))
    labels = metadata.get("features")
    if not len(names) and isinstance(labels, (list, tuple)):
        names = labels
    if not all(isinstance(name, str) and "\0" not in name for name in names):
        names = ()
    if len(names):
        metadata.setdefault("features", tuple(str(name) for name in names))
    try:
        native = Model(model, output, sessions, kind, tuple(names))
    except ValueError as exc:
        raise InputError(f"onnx: {exc}") from exc
    return OnnxSource(native, sha256(model).hexdigest(), output, sessions, metadata, record)


def _register_lightgbm(estimator_type, classification):
    """Teach skl2onnx about the final pipeline step without replacing a user's converter."""
    from skl2onnx import get_model_alias, update_registered_converter

    try:
        get_model_alias(estimator_type)
        return
    except RuntimeError:  # No converter registered for this class.
        pass

    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
    from skl2onnx.common.shape_calculator import (
        calculate_linear_classifier_output_shapes,
        calculate_linear_regressor_output_shapes,
    )

    shape = (calculate_linear_classifier_output_shapes if classification
             else calculate_linear_regressor_output_shapes)
    options = {"nocl": [True, False], "zipmap": [True, False, "columns"]} if classification else None
    update_registered_converter(estimator_type, "LightGbm" + estimator_type.__name__,
                                shape, convert_lightgbm, options=options)


def _sklearn_graph(estimator):
    from sklearn.base import is_classifier, is_regressor
    from sklearn.pipeline import Pipeline
    from skl2onnx import to_onnx

    final = estimator
    while isinstance(final, Pipeline) and final.steps:
        final = final.steps[-1][1]
    opset = 18
    # A fitted LightGBM object already has its package loaded. Avoid importing
    # its native library for ordinary scikit-learn models.
    if "lightgbm" in sys.modules:
        from lightgbm import Booster, LGBMClassifier, LGBMRegressor

        if isinstance(estimator, Booster):
            from onnxmltools import convert_lightgbm
            from onnxmltools.convert.common.data_types import FloatTensorType

            row_type = FloatTensorType([None, estimator.num_feature()])
            graph = convert_lightgbm(estimator, initial_types=[("features", row_type)],
                                     target_opset=15, zipmap=False)
            # A native Booster has no sklearn estimator tags.
            return graph, len(graph.graph.output) == 2
        if isinstance(final, (LGBMClassifier, LGBMRegressor)):
            _register_lightgbm(type(final), isinstance(final, LGBMClassifier))
            opset = {"": 18, "ai.onnx.ml": 3}

    width = getattr(estimator, "n_features_in_", None)
    if not isinstance(width, (int, np.integer)) or width < 1:
        raise InputError("inputs.sklearn expects a fitted estimator with n_features_in_")
    classifier = is_classifier(estimator)
    if classifier and not callable(getattr(estimator, "predict_proba", None)):
        raise InputError("a classifier must support predict_proba")
    if not classifier and not is_regressor(estimator):
        raise InputError("expected a fitted regressor or classifier")

    # A dense probability tensor preserves the order of estimator.classes_.
    options = {id(estimator): {"zipmap": False}} if classifier else None
    row = np.zeros((1, int(width)), dtype=np.float32)
    return to_onnx(estimator, row, target_opset=opset, options=options), classifier


def sklearn(estimator, *, method: Literal["predict", "predict_proba"] | None = None,
            sessions: int | None = None, metadata: Mapping[str, Any] | None = None,
            record: bool = False) -> OnnxSource:
    """Convert a fitted estimator or pipeline once and bind it as an ONNX input.

    Accepts scikit-learn estimators, pipelines ending in an LGBMRegressor or
    LGBMClassifier, and LightGBM boosters.

    Pass numeric features in training order. A regressor supplies one value
    to ``predict`` or several to ``predict_into``. A classifier supplies probabilities
    to ``predict_proba`` in ``classes_`` order. The optional ``method`` checks
    that the estimator supports the requested operation. Available feature
    names and class labels populate missing ``features`` and ``classes`` metadata.
    For other tensor types or converter options, export with skl2onnx and
    pass the graph to ``inputs.onnx``.
    """
    if method not in (None, "predict", "predict_proba"):
        raise InputError('method must be "predict" or "predict_proba"')
    try:
        from onnx import ModelProto

        graph, classifier = _sklearn_graph(estimator)
    except ImportError as exc:
        raise ImportError('For inputs.sklearn, run pip install "pycimba[sklearn]"') from exc
    except InputError:
        raise
    except (RuntimeError, ValueError, TypeError) as exc:
        raise InputError(f"skl2onnx could not convert {type(estimator).__name__}. "
                         "For a custom export use inputs.onnx(graph).") from exc

    if not isinstance(graph, ModelProto):
        raise InputError("expected an ONNX ModelProto from the converter")
    if method == "predict_proba" and not classifier:
        raise InputError("predict_proba requires a classifier")
    if method == "predict" and classifier:
        raise InputError("predict requires a regressor. For classifiers use predict_proba")
    outputs = graph.graph.output
    if len(outputs) != (2 if classifier else 1):
        raise InputError("unexpected number of ONNX outputs for this estimator")
    # Both converters emit labels first, followed by class probabilities.
    output = outputs[1].name if classifier else None
    kind = EstimatorKind.CLASSIFIER if classifier else EstimatorKind.REGRESSOR
    names = getattr(estimator, "feature_names_in_", None)
    if names is None:
        names = estimator.feature_name() if hasattr(estimator, "feature_name") else ()
    classes = getattr(estimator, "classes_", None) if classifier else None
    return _bind(graph, output, sessions, metadata, record, kind, names, classes)
