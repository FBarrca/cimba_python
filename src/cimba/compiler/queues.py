"""Container, fractional container and typed store methods."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import from_dtype, types

from cimba.engine.symbols import external
from cimba.layout import STORE_MODEL_TARGETS, RecordLayout
from cimba.modeling import PriorityStore, Store
from cimba.schema import ClassSchema
from .calls import handle_call, signed_count
from .handles import handle_field, record_address, record_method
from .numba_compat import intrinsic
from .views import model_class_of, register_reachable_views

_native_container_put = external("cpy_buffer_put")
_native_container_get = external("cpy_buffer_get")
_native_container_mean = external("cpy_buffer_mean_level")
_native_container_level = external("cpy_buffer_level")
_native_container_history = external("cpy_buffer_history")
_native_fractional_put = external("cpy_fractional_put")
_native_fractional_get = external("cpy_fractional_get")
_native_fractional_round = external("cpy_fractional_round")
_native_fractional_level = external("cpy_fractional_level")
_native_fractional_mean = external("cpy_fractional_mean_level")
_native_fractional_max = external("cpy_fractional_max_level")
_native_timeseries_max = external("cpy_timeseries_max")
_store_put_model = external("cpy_store_put_model")
_store_get_model = external("cpy_store_get_model")
_priority_put_model = external("cpy_priority_put_model")
_priority_get_model = external("cpy_priority_get_model")
_priority_enqueue_model = external("cpy_priority_enqueue_model")
_priority_cancel = external("cpy_priority_cancel")
_priority_position = external("cpy_priority_position")


# Numeric stores pass scalars directly to the native operation. Model
# stores need the target class checks and record-pointer conversions below.
for _kind, _store in (("store", Store), ("priority", PriorityStore)):
    for _type in ("int", "float"):
        _handle = f"{_kind}_{_type}_handle"
        handle_call(_handle, _store.put, f"cpy_{_kind}_put_{_type}", discard=True)
        handle_call(_handle, _store.get, f"cpy_{_kind}_get_{_type}")
    for _type in ("int", "float", "model"):
        handle_call(f"{_kind}_{_type}_handle", _store.length, f"cpy_{_kind}_length")


def _container_handle(record) -> bool:
    return handle_field(record) == "container_handle"


def _fractional_handle(record) -> bool:
    return handle_field(record) == "fractional_handle"


def _level_handle(record) -> bool:
    return _container_handle(record) or _fractional_handle(record)


def _whole_amount(amount, method):
    """Container amounts are whole units; a float would be truncated."""
    if not isinstance(amount, (types.Integer, types.Omitted)):
        raise TypeError(f"Container.{method}() takes an int amount, got {amount}; "
                        "use FractionalContainer for fractional amounts")


def _queue_handle(record) -> bool:
    return handle_field(record) in ("container_handle", "fractional_handle",
                                    "store_model_handle", "priority_model_handle")


def _model_store_target(record):
    field = record.fields.get("store_model_handle") or record.fields.get("priority_model_handle")
    target = STORE_MODEL_TARGETS.get(field.title) if field else None
    if target is not None:
        register_reachable_views(ClassSchema.of(target))
    return target


@lru_cache(maxsize=512)
def _model_pointer_cast(record_type):
    """A model handle already points at the record expected by compiled code."""

    @intrinsic
    def cast(typing_context, address):
        if not isinstance(address, types.Integer):
            return None

        def codegen(context, builder, signature, arguments):
            return builder.inttoptr(arguments[0], context.get_value_type(record_type))

        return record_type(address), codegen

    return cast


@record_method("put", _queue_handle)
def queue_put(record, value, priority=0):
    if _container_handle(record):
        _whole_amount(value, "put")
        def put_whole(record, value, priority=0):
            _native_container_put(record.container_handle, value)
        return put_whole
    if _fractional_handle(record):
        def put_fraction(record, value, priority=0):
            return _native_fractional_put(record.fractional_handle, float(value))
        return put_fraction
    if "store_model_handle" in record.fields:
        actual = model_class_of(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("Store value must be a model of its declared type")
        def put_model(record, value, priority=0):
            _store_put_model(record.store_model_handle, record_address(value))
        return put_model
    if "priority_model_handle" in record.fields:
        actual = model_class_of(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("PriorityStore value must be a model of its declared type")
        def put_ranked_model(record, value, priority=0):
            _priority_put_model(record.priority_model_handle,
                                record_address(value), int(priority))
        return put_ranked_model


def _priority_handle(record):
    return handle_field(record) in (
        "priority_int_handle", "priority_float_handle", "priority_model_handle")


@record_method("enqueue", _priority_handle)
def priority_enqueue(record, value, priority=0):
    if "priority_model_handle" in record.fields:
        actual = model_class_of(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("PriorityStore value must match its model type")
        def implementation(record, value, priority=0):
            # A ticket is a running count: the same bits, never clamped
            return np.int64(_priority_enqueue_model(
                record.priority_model_handle, record_address(value), int(priority)))
        return implementation


@record_method("cancel", _priority_handle)
def priority_cancel(record, handle):
    if "priority_model_handle" in record.fields:
        def implementation(record, handle):
            return bool(_priority_cancel(record.priority_model_handle,
                                         int(handle)))
        return implementation


@record_method("position", _priority_handle)
def priority_position(record, handle):
    if "priority_model_handle" in record.fields:
        def implementation(record, handle):
            return signed_count(_priority_position(
                record.priority_model_handle, int(handle)))
        return implementation


@record_method("get", _queue_handle)
def queue_get(record, amount=0):
    if _container_handle(record):
        _whole_amount(amount, "get")
        def get_container(record, amount=0):
            _native_container_get(record.container_handle, amount)
        return get_container
    if _fractional_handle(record):
        def get_fractional(record, amount=0):
            return _native_fractional_get(record.fractional_handle, float(amount))
        return get_fractional
    if "store_model_handle" in record.fields:
        target = _model_store_target(record)
        item_type = from_dtype(RecordLayout.of(ClassSchema.of(target)).dtype)
        cast = _model_pointer_cast(item_type)
        def get_store_model(record, amount=0):
            return cast(_store_get_model(record.store_model_handle))
        return get_store_model
    if "priority_model_handle" in record.fields:
        target = _model_store_target(record)
        item_type = from_dtype(RecordLayout.of(ClassSchema.of(target)).dtype)
        cast = _model_pointer_cast(item_type)
        def get_priority_model(record, amount=0):
            return cast(_priority_get_model(record.priority_model_handle))
        return get_priority_model


@record_method("mean_level", _level_handle)
def container_mean_level(record):
    if _container_handle(record):
        def implementation(record):
            return _native_container_mean(record.container_handle)
        return implementation
    if _fractional_handle(record):
        def implementation(record):
            return _native_fractional_mean(record.fractional_handle)
        return implementation


@record_method("max_level", _level_handle)
def container_max_level(record):
    if _container_handle(record):
        def implementation(record):
            return _native_timeseries_max(
                _native_container_history(record.container_handle))
        return implementation
    if _fractional_handle(record):
        def implementation(record):
            return _native_fractional_max(record.fractional_handle)
        return implementation


@record_method("round", _fractional_handle)
def fractional_round(record, amount):
    def implementation(record, amount):
        return _native_fractional_round(record.fractional_handle, float(amount))
    return implementation


@record_method("level", _level_handle)
def container_level(record):
    if _container_handle(record):
        def implementation(record):
            return signed_count(_native_container_level(record.container_handle))
        return implementation
    if _fractional_handle(record):
        def implementation(record):
            return _native_fractional_level(record.fractional_handle)
        return implementation
