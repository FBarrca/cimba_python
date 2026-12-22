"""Pure NumPy descriptions of the versioned native trial ABI."""

from __future__ import annotations

from enum import IntEnum

import numpy as np

ABI_VERSION = 11
POINTER = np.uintp

INPUT_DISTRIBUTION = 1
INPUT_ROWS = 2
INPUT_EMPTY = 3
INPUT_ONNX = 4
INPUT_REPLAY = 5

DISTRIBUTIONS = {
    "exponential": 1, "normal": 2, "gamma": 3, "lognormal": 4,
    "weibull": 5, "poisson": 6, "triangular": 7, "pert": 8,
    "categorical": 9, "uniform": 10, "logistic": 11,
    "cauchy": 12, "erlang": 13, "beta": 14, "pert_mod": 15,
    "rayleigh": 16, "bernoulli": 17, "geometric": 18, "binomial": 19,
    "negative_binomial": 20, "pareto": 21, "chi_squared": 22,
    "f_dist": 23, "student_t": 24, "dice": 25,
    "hyperexponential": 26, "hypoexponential": 27,
}
POLICIES = {"fail": 1, "wrap": 2, "end_trial": 3, "extend": 4}


class EstimatorKind(IntEnum):
    GRAPH = 0
    REGRESSOR = 1
    CLASSIFIER = 2


# One solver method of one model in one trial. The parameters follow, then the variables.
SOLVER_STATE = np.dtype([
    ("solver", POINTER), ("serial", np.uint64), ("solves", np.uint64),
    ("status", np.int64), ("objective", np.float64),
], align=True)
SOLVER_DIMENSIONS = 8


class InputElement(IntEnum):
    """Scalar storage and struct format codes for prediction logs."""

    FLOAT = ord("d")
    INT = ord("q")
    UINT = ord("Q")
    BOOL = ord("?")


class InputStatus(IntEnum):
    OK = 0
    FAILED = 1
    EXHAUSTED = 3


class TrialStatus(IntEnum):
    PENDING = 0
    RUNNING = 1
    OK = 2
    FAILED = 3
    EXHAUSTED = 4


class EntityKind(IntEnum):
    CONTAINER = 1
    RESOURCE = 2
    DATASET = 3
    STORE = 4
    PRIORITY_STORE = 5
    CONDITION = 6
    FRACTIONAL = 7


FEATURE_TYPE = np.dtype([("element", np.uint8), ("is_array", np.uint8)], align=True)
ARRAY_SLOT = np.dtype([("data", POINTER), ("length", np.int64)], align=True)
ARGUMENT = np.dtype({
    "names": ["number", "integer", "unsigned_integer", "boolean", "array"],
    "formats": [np.float64, np.int64, np.uint64, np.uint8, POINTER],
    "offsets": [0, 0, 0, 0, 0],
}, align=True)

PREDICTION = np.dtype([
    ("time", np.float64), ("spawn", np.uint64), ("width", np.int64),
    ("probabilities", np.uint32), ("output_element", np.uint32),
    ("features", np.uint64), ("bytes", np.uint64),
], align=True)

PREDICTION_LOG = np.dtype([
    ("data", POINTER), ("count", np.uint64), ("bytes", np.uint64), ("capacity", np.uint64),
    ("read", np.uint64),
], align=True)

PREDICTION_STATE = np.dtype([
    ("model", POINTER), ("log", POINTER), ("spawn", np.uint64), ("requests", np.uint64),
], align=True)

INPUT_SLOT = np.dtype([
    ("kind", np.uint32), ("policy", np.uint32),
    ("distribution", np.uint32), ("status", np.uint32),
    ("parameters", np.float64, (4,)),
    (("stream_state", "prediction"), PREDICTION_STATE),
    ("data", POINTER), ("length", np.uint64), ("cursor", np.uint64),
    ("step", np.float64), ("origin", np.float64), ("available_after", np.float64),
    ("binding", np.uint64), ("indexed_size", np.uint64),
    ("history", POINTER), (("required_length", "history_capacity"), np.uint64),
], align=True)

# The trial status distinguishes a failure message from a retry request.
INPUT_RETRY = np.dtype([("binding", np.uint64), ("required_length", np.uint64)], align=True)
TRIAL_FAILURE = np.dtype({
    "names": ["error", "retry"], "formats": ["S256", INPUT_RETRY], "offsets": [0, 0],
}, align=True)

TRIAL_HEADER = np.dtype([
    ("seed", np.uint64), ("trial_index", np.uint64),
    ("warmup", np.float64), ("duration", np.float64),
    ("cooldown", np.float64), ("status", np.uint32),
    ("failure", TRIAL_FAILURE), ("capture", POINTER),
    ("descriptor", POINTER),
], align=True)

ENTITY_DESCRIPTOR = np.dtype([
    ("record_offset", np.uint64), ("field_offset", np.uint64),
    ("kind", np.uint32), ("reserved", np.uint32),
    ("capacity", np.uint64), (("history_reserve", "initial"), np.uint64),
    ("scale", np.float64), ("name", "S32"),
], align=True)

CAPTURE_SERIES = np.dtype([
    ("count", np.uint64), ("time", POINTER), ("value", POINTER),
], align=True)

PROCESS_DESCRIPTOR = np.dtype([
    ("record_offset", np.uint64), ("callback", POINTER),
    ("priority", np.int64), ("copies", np.uint64), ("name", "S32"),
], align=True)

HOOK_DESCRIPTOR = np.dtype([
    ("record_offset", np.uint64), ("callback", POINTER),
], align=True)

INPUT_DESCRIPTOR = np.dtype([
    ("record_offset", np.uint64), ("field_offset", np.uint64),
    ("name", "S96"),
], align=True)

OBSERVATION_DESCRIPTOR = np.dtype([
    ("condition", np.uint64), ("subject", np.uint64),
], align=True)

TRIAL_DESCRIPTOR = np.dtype([
    ("entities", POINTER), ("entity_count", np.uint64),
    ("processes", POINTER), ("process_count", np.uint64),
    ("starts", POINTER), ("start_count", np.uint64),
    ("ends", POINTER), ("end_count", np.uint64),
    ("inputs", POINTER), ("input_count", np.uint64),
    ("observations", POINTER), ("observation_count", np.uint64),
], align=True)
