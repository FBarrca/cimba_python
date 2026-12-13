"""Fitted estimators evaluated in a running trial and their recorded predictions."""

from __future__ import annotations

import struct
import sys
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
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
class PredictionSource(Input[Any]):
    """A snapshot of a fitted estimator and its provenance."""

    _model: Model = field(repr=False)
    fingerprint: str
    sessions: int | None
    metadata: dict[str, Any]
    record: bool
    on_exhausted = "fail"

    def describe(self) -> dict[str, Any]:
        return {
            "version": 1, "method": "sklearn", "features": self._model.features,
            "sessions": self.sessions, "sha256": self.fingerprint,
            "metadata": deepcopy(self.metadata), "record": self.record,
        }


def _bind(graph, kind: EstimatorKind, *, output: str | None, sessions: int | None,
          record: bool, metadata: Mapping[str, Any] | None = None,
          names=(), classes=None) -> PredictionSource:
    """Freeze the converted estimator and load the native model once."""
    from cimba.engine.onnx import Model

    data = graph.SerializeToString()
    if not data:
        raise InputError("inputs.sklearn received an empty model from the converter")
    if output is not None and (not output or "\0" in output):
        raise InputError("invalid output name from the estimator converter")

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
        native = Model(data, output, sessions, kind, tuple(names))
    except ValueError as exc:
        raise InputError(f"inputs.sklearn: {exc}") from exc
    return PredictionSource(native, sha256(data).hexdigest(), sessions, metadata, record)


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
        raise InputError("inputs.sklearn expects a fitted estimator with n_features_in_ "
                         "or a LightGBM Booster")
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
            record: bool = False) -> PredictionSource:
    """Bind a fitted scikit-learn or LightGBM model to an input.

    Pass a fitted regressor, classifier, pipeline or LightGBM Booster.
    PyCimba converts the fitted model once. Bind a new source after refitting.

    Pass numeric features in training order. A regressor supplies one value
    to ``predict`` or several to ``predict_into``. A classifier supplies probabilities
    to ``predict_proba`` in ``classes_`` order. The optional ``method`` checks
    that the estimator supports the requested operation. Available feature
    names and class labels populate missing ``features`` and ``classes`` metadata.
    """
    if method not in (None, "predict", "predict_proba"):
        raise InputError('method must be "predict" or "predict_proba"')
    if sessions is not None and (type(sessions) is not int or sessions < 1):
        raise InputError("sessions must be a positive integer")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise InputError("metadata must be a mapping")
    if not isinstance(record, bool):
        raise InputError("record must be a boolean")
    try:
        from onnx import ModelProto

        graph, classifier = _sklearn_graph(estimator)
    except ImportError as exc:
        raise ImportError('For inputs.sklearn, run pip install "pycimba[sklearn]"') from exc
    except InputError:
        raise
    except (RuntimeError, ValueError, TypeError) as exc:
        raise InputError(f"inputs.sklearn could not convert {type(estimator).__name__}. "
                         "Check that the estimator and all pipeline steps have converters.") from exc

    if not isinstance(graph, ModelProto):
        raise InputError("invalid model returned by the estimator converter")
    if method == "predict_proba" and not classifier:
        raise InputError("predict_proba requires a classifier")
    if method == "predict" and classifier:
        raise InputError("predict requires a regressor. For classifiers use predict_proba")
    outputs = graph.graph.output
    if len(outputs) != (2 if classifier else 1):
        raise InputError("unexpected number of outputs for this estimator")
    # Both converters emit labels first, followed by class probabilities.
    output = outputs[1].name if classifier else None
    kind = EstimatorKind.CLASSIFIER if classifier else EstimatorKind.REGRESSOR
    names = getattr(estimator, "feature_names_in_", None)
    if names is None:
        names = estimator.feature_name() if hasattr(estimator, "feature_name") else ()
    classes = getattr(estimator, "classes_", None) if classifier else None
    return _bind(graph, kind, output=output, sessions=sessions, record=record,
                 metadata=metadata, names=names, classes=classes)
