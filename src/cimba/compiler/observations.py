"""Dataset and condition handle methods."""

from __future__ import annotations

from math import inf

from cimba.engine.symbols import external
from cimba.modeling import Condition, Dataset
from .calls import handle_call
from .handles import handle_field, record_method
from .views import PredicateHandleType

_condition_wait = external("cpy_condition_wait_until")

handle_call("dataset_handle", Dataset.record, "cmb_dataset_add", discard=True)
handle_call("dataset_handle", Dataset.sample_mean, "cpy_dataset_mean")
handle_call("dataset_handle", Dataset.sample_count, "cpy_dataset_count")
handle_call("dataset_handle", Dataset.sample_max, "cpy_dataset_max")
handle_call("condition_handle", Condition.signal, "cpy_condition_signal", discard=True)


def _condition_handle(record) -> bool:
    return handle_field(record) == "condition_handle"


@record_method("wait_until", _condition_handle)
def condition_wait(record, predicate, timeout=inf):
    if isinstance(predicate, PredicateHandleType):
        def implementation(record, predicate, timeout=inf):
            return bool(_condition_wait(record.condition_handle, predicate.callback,
                                        predicate.context, float(timeout)))
        return implementation
