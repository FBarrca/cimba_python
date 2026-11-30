"""Numba operations on typed record handles, independent of input sources."""

from __future__ import annotations

import ctypes
from math import inf
from functools import lru_cache
from typing import Any, cast as type_cast

from llvmlite import ir
from numba import carray, from_dtype, types
from numba.extending import intrinsic, overload, overload_method

from cimba.engine.symbols import register
from cimba.layout import MODEL_RECORD_CLASSES, STORE_MODEL_TARGETS, RecordLayout
from cimba.modeling import (
    Process, acquire_any, end_trial, hold, is_dynamic, log, now, release, schedule, suspend, this_process,
)
from cimba.schema import ClassSchema
from .numba_compat import cgutils, infer_getattr, make_overload_method_template
from .views import (
    CollectionViewType, EventHandleType, PredicateHandleType, PROCESS_HANDLE,
    ProcessHandleType, SCHEDULED_HANDLE, ScheduledHandleType,
    register_reachable_views,
)

for _name in ("cpy_process_hold", "cmb_time", "cpy_buffer_put",
              "cpy_buffer_get", "cpy_buffer_mean_level", "cpy_buffer_level",
              "cpy_buffer_history", "cpy_timeseries_max", "cimba_trial_abandon",
              "cpy_fractional_put", "cpy_fractional_get", "cpy_fractional_round",
              "cpy_fractional_level",
              "cpy_fractional_mean_level", "cpy_fractional_max_level",
              "cpy_resource_acquire", "cpy_resource_preempt",
              "cpy_resource_acquire_ranked", "cpy_resource_preempt_ranked",
              "cpy_resource_acquire_any", "cpy_resourcepool_held", "cpy_resource_release",
              "cpy_resourcepool_available",
              "cpy_resourcepool_mean_in_use", "cpy_resourcepool_mean_capacity",
              "cpy_resourcepool_utilization", "cpy_resourcepool_capacity",
              "cpy_resource_set_capacity", "cmb_dataset_add", "cmb_dataset_add_many", "cmb_dataset_reserve",
              "cpy_dataset_mean", "cpy_dataset_count", "cpy_dataset_max",
              "cpy_store_put_int", "cpy_store_get_int",
              "cpy_store_put_float", "cpy_store_get_float",
              "cpy_store_put_model", "cpy_store_get_model",
              "cpy_priority_put_int", "cpy_priority_get_int",
              "cpy_priority_put_float", "cpy_priority_get_float",
              "cpy_priority_put_model", "cpy_priority_get_model",
              "cpy_priority_enqueue_model", "cpy_priority_cancel",
              "cpy_priority_position", "cpy_priority_length",
              "cpy_store_length",
              "cpy_condition_wait_until", "cpy_condition_signal",
              "cpy_schedule_event", "cpy_schedule_cancel",
              "cpy_schedule_pending", "cpy_model_release", "cpy_model_is_dynamic",
              "cpy_process_current", "cpy_process_yield",
              "cpy_process_status", "cpy_process_timer_set",
              "cpy_process_resume", "cpy_process_interrupt",
              "cmb_process_priority_set",
              "cmb_process_timers_clear",
              "cpy_end_trial", "cpy_logger_user_msg", "cpy_logger_user_f64"):
    register(_name)

_native_hold = types.ExternalFunction("cpy_process_hold", types.int64(types.float64))
_native_time = types.ExternalFunction("cmb_time", types.float64())
_native_container_put = types.ExternalFunction(
    "cpy_buffer_put", types.int64(types.intp, types.uint64))
_native_container_get = types.ExternalFunction(
    "cpy_buffer_get", types.int64(types.intp, types.uint64))
_native_container_mean = types.ExternalFunction(
    "cpy_buffer_mean_level", types.float64(types.intp))
_native_container_level = types.ExternalFunction(
    "cpy_buffer_level", types.uint64(types.intp))
_native_container_history = types.ExternalFunction(
    "cpy_buffer_history", types.intp(types.intp))
_native_fractional_put = types.ExternalFunction(
    "cpy_fractional_put", types.float64(types.intp, types.float64))
_native_fractional_get = types.ExternalFunction(
    "cpy_fractional_get", types.float64(types.intp, types.float64))
_native_fractional_round = types.ExternalFunction(
    "cpy_fractional_round", types.float64(types.intp, types.float64))
_native_fractional_level = types.ExternalFunction(
    "cpy_fractional_level", types.float64(types.intp))
_native_fractional_mean = types.ExternalFunction(
    "cpy_fractional_mean_level", types.float64(types.intp))
_native_fractional_max = types.ExternalFunction(
    "cpy_fractional_max_level", types.float64(types.intp))
_native_timeseries_max = types.ExternalFunction(
    "cpy_timeseries_max", types.float64(types.intp))
_native_abandon = types.ExternalFunction("cimba_trial_abandon", types.void())
_native_resource_acquire = types.ExternalFunction(
    "cpy_resource_acquire", types.int64(types.intp, types.uint64))
_native_resource_preempt = types.ExternalFunction(
    "cpy_resource_preempt", types.int64(types.intp, types.uint64))
_native_resource_acquire_ranked = types.ExternalFunction(
    "cpy_resource_acquire_ranked",
    types.int64(types.intp, types.uint64, types.int64))
_native_resource_preempt_ranked = types.ExternalFunction(
    "cpy_resource_preempt_ranked",
    types.int64(types.intp, types.uint64, types.int64))
_native_resource_held = types.ExternalFunction(
    "cpy_resourcepool_held", types.uint64(types.intp, types.intp))
_native_resource_available = types.ExternalFunction(
    "cpy_resourcepool_available", types.uint64(types.intp))
_native_resource_release = types.ExternalFunction(
    "cpy_resource_release", types.void(types.intp, types.uint64))
_native_resource_mean = types.ExternalFunction(
    "cpy_resourcepool_mean_in_use", types.float64(types.intp))
_native_resource_mean_capacity = types.ExternalFunction(
    "cpy_resourcepool_mean_capacity", types.float64(types.intp))
_native_resource_utilization = types.ExternalFunction(
    "cpy_resourcepool_utilization", types.float64(types.intp))
_native_resource_capacity = types.ExternalFunction(
    "cpy_resourcepool_capacity", types.uint64(types.intp))
_native_resource_set_capacity = types.ExternalFunction(
    "cpy_resource_set_capacity", types.void(types.intp, types.int64, types.uint64))
_native_dataset_add = types.ExternalFunction(
    "cmb_dataset_add", types.uint64(types.intp, types.float64))
_native_dataset_mean = types.ExternalFunction(
    "cpy_dataset_mean", types.float64(types.intp))
_native_dataset_count = types.ExternalFunction(
    "cpy_dataset_count", types.uint64(types.intp))
_native_dataset_max = types.ExternalFunction(
    "cpy_dataset_max", types.float64(types.intp))
_store_put_int = types.ExternalFunction(
    "cpy_store_put_int", types.int64(types.intp, types.int64))
_store_get_int = types.ExternalFunction(
    "cpy_store_get_int", types.int64(types.intp))
_store_put_float = types.ExternalFunction(
    "cpy_store_put_float", types.int64(types.intp, types.float64))
_store_get_float = types.ExternalFunction(
    "cpy_store_get_float", types.float64(types.intp))
_store_put_model = types.ExternalFunction(
    "cpy_store_put_model", types.int64(types.intp, types.intp))
_store_get_model = types.ExternalFunction(
    "cpy_store_get_model", types.intp(types.intp))
_priority_put_int = types.ExternalFunction(
    "cpy_priority_put_int", types.int64(types.intp, types.int64, types.int64))
_priority_get_int = types.ExternalFunction(
    "cpy_priority_get_int", types.int64(types.intp))
_priority_put_float = types.ExternalFunction(
    "cpy_priority_put_float", types.int64(types.intp, types.float64, types.int64))
_priority_get_float = types.ExternalFunction(
    "cpy_priority_get_float", types.float64(types.intp))
_priority_put_model = types.ExternalFunction(
    "cpy_priority_put_model", types.int64(types.intp, types.intp, types.int64))
_priority_get_model = types.ExternalFunction(
    "cpy_priority_get_model", types.intp(types.intp))
_priority_enqueue_model = types.ExternalFunction(
    "cpy_priority_enqueue_model", types.uint64(types.intp, types.intp,
                                                types.int64))
_priority_cancel = types.ExternalFunction(
    "cpy_priority_cancel", types.uint64(types.intp, types.uint64))
_priority_position = types.ExternalFunction(
    "cpy_priority_position", types.uint64(types.intp, types.uint64))
_priority_length = types.ExternalFunction(
    "cpy_priority_length", types.uint64(types.intp))
_store_length = types.ExternalFunction(
    "cpy_store_length", types.uint64(types.intp))
_condition_wait = types.ExternalFunction(
    "cpy_condition_wait_until",
    types.int64(types.intp, types.intp, types.intp, types.float64))
_condition_signal = types.ExternalFunction(
    "cpy_condition_signal", types.uint64(types.intp))
_schedule_event = types.ExternalFunction(
    "cpy_schedule_event", types.uint64(
        types.intp, types.intp, types.float64, types.int64))
_event_cancel = types.ExternalFunction(
    "cpy_schedule_cancel", types.uint64(types.uint64))
_event_pending = types.ExternalFunction(
    "cpy_schedule_pending", types.uint64(types.uint64))
_model_release = types.ExternalFunction(
    "cpy_model_release", types.void(types.intp))
_model_is_dynamic = types.ExternalFunction(
    "cpy_model_is_dynamic", types.int64(types.intp))
_process_current = types.ExternalFunction(
    "cpy_process_current", types.intp())
_process_yield = types.ExternalFunction(
    "cpy_process_yield", types.int64())
_process_status = types.ExternalFunction(
    "cpy_process_status", types.int64(types.intp))
_process_timer_set = types.ExternalFunction(
    "cpy_process_timer_set", types.uint64(types.intp, types.float64,
                                         types.int64))
_process_resume = types.ExternalFunction(
    "cpy_process_resume", types.void(types.intp, types.int64))
_process_interrupt = types.ExternalFunction(
    "cpy_process_interrupt", types.void(types.intp, types.int64,
                                        types.int64))
_process_priority_set = types.ExternalFunction(
    "cmb_process_priority_set", types.void(types.intp, types.int64))
_process_timers_clear = types.ExternalFunction(
    "cmb_process_timers_clear", types.void(types.intp))
_end_trial = types.ExternalFunction("cpy_end_trial", types.void())
_log_message = types.ExternalFunction(
    "cpy_logger_user_msg", types.void(types.uint32, types.intp))
_log_value = types.ExternalFunction(
    "cpy_logger_user_f64", types.void(types.uint32, types.intp, types.float64))
_log_buffers = {}


@overload(log, prefer_literal=True)
def model_log(flags, message, value=None):
    if not isinstance(message, types.StringLiteral):
        return None
    buffer = _log_buffers.setdefault(
        message.literal_value,
        ctypes.create_string_buffer(message.literal_value.encode("utf-8")),
    )
    address = ctypes.addressof(buffer)
    if value is None or isinstance(value, (types.NoneType, types.Omitted)):
        def implementation(flags, message, value=None):
            _log_message(flags, address)
    else:
        def implementation(flags, message, value=None):
            _log_value(flags, address, float(value))  # pyright: ignore[reportArgumentType]
    return implementation


@intrinsic
def scheduled_from_id(typing_context, handle):
    if not isinstance(handle, types.Integer):
        return None

    def codegen(context, builder, signature, arguments):
        proxy = cgutils.create_struct_proxy(SCHEDULED_HANDLE)(context, builder)
        proxy.handle = context.cast(builder, arguments[0], handle, types.uint64)
        return proxy._getvalue()

    return SCHEDULED_HANDLE(handle), codegen


@intrinsic
def process_from_pointer(typing_context, pointer):
    if not isinstance(pointer, types.Integer):
        return None

    def codegen(context, builder, signature, arguments):
        proxy = cgutils.create_struct_proxy(PROCESS_HANDLE)(context, builder)
        proxy.pointer = context.cast(builder, arguments[0], pointer, types.intp)
        return proxy._getvalue()

    return PROCESS_HANDLE(pointer), codegen


@intrinsic
def record_address(typing_context, value):
    if not isinstance(value, types.Record):
        raise TypeError("expected a model or handle record")

    def codegen(context, builder, signature, arguments):
        return builder.ptrtoint(arguments[0], context.get_value_type(types.intp))

    return types.intp(value), codegen


@intrinsic
def native_input_next(typing_context, address):
    if not isinstance(address, types.Integer):
        raise TypeError("input address must be an integer")
    register("cpy_input_next")

    def codegen(context, builder, signature, arguments):
        fnty = ir.FunctionType(ir.DoubleType(), [context.get_value_type(types.intp)])
        fn = cgutils.get_or_insert_function(builder.module, fnty,
                                            "cpy_input_next")
        return builder.call(fn, [arguments[0]])

    return types.float64(address), codegen


@intrinsic
def native_series_at(typing_context, address, time):
    if not isinstance(address, types.Integer) or not isinstance(time, types.Float):
        raise TypeError("series requires an address and float time")
    register("cpy_series_at")

    def codegen(context, builder, signature, arguments):
        fnty = ir.FunctionType(ir.DoubleType(),
                               [context.get_value_type(types.intp), ir.DoubleType()])
        fn = cgutils.get_or_insert_function(builder.module, fnty,
                                            "cpy_series_at")
        return builder.call(fn, arguments)

    return types.float64(address, time), codegen


@intrinsic
def native_series_now(typing_context, address):
    if not isinstance(address, types.Integer):
        raise TypeError("series address must be an integer")
    register("cpy_series_now")

    def codegen(context, builder, signature, arguments):
        fnty = ir.FunctionType(ir.DoubleType(), [context.get_value_type(types.intp)])
        fn = cgutils.get_or_insert_function(builder.module, fnty,
                                            "cpy_series_now")
        return builder.call(fn, arguments)

    return types.float64(address), codegen


# Numba intrinsics are invoked with compiled arguments, not their Python
# typing-function signatures exposed by static analysis.
_input_next_draw = type_cast(Any, native_input_next)
_series_at_draw = type_cast(Any, native_series_at)
_series_now_draw = type_cast(Any, native_series_now)
_process_handle = type_cast(Any, process_from_pointer)
_scheduled_handle = type_cast(Any, scheduled_from_id)


def _record_method(name, predicate, prefer_literal=False):
    """Register a method only on its handle record kind.

    Numba's ordinary ``overload_method(types.Record, ...)`` claims the method
    name on *every* record, including unrelated model fields with that name.
    Restricting attribute resolution here keeps handle methods transparent to
    ordinary record attributes. ``prefer_literal`` types literal arguments as
    literals, for arguments resolved at compile time.
    """
    def decorate(function):
        base = make_overload_method_template(
            types.Record, name, function, inline="never",
            prefer_literal=prefer_literal)

        class HandleMethod(base):
            def _resolve(self, record, attr):  # pyright: ignore[reportIncompatibleMethodOverride]
                if not predicate(record):
                    return None
                return super()._resolve(record, attr)

        infer_getattr(HandleMethod)
        overload(function, prefer_literal=prefer_literal)(function)
        return function
    return decorate


def _input_slot(record) -> bool:
    return isinstance(record, types.Record) and all(
        name in record.fields for name in ("kind", "stream_state", "cursor", "step"))


@_record_method("next", _input_slot)
def input_next(record):
    if _input_slot(record):
        if "__cimba_input_int" in record.fields:
            def next_int(record):
                value = _input_next_draw(record_address(record))
                if record.status != 0:
                    _native_abandon()
                return int(value)
            return next_int
        if "__cimba_input_bool" in record.fields:
            def next_bool(record):
                value = _input_next_draw(record_address(record))
                if record.status != 0:
                    _native_abandon()
                return bool(value)
            return next_bool
        def next_float(record):
            value = _input_next_draw(record_address(record))
            if record.status != 0:
                _native_abandon()
            return value
        return next_float


@_record_method("at", _input_slot)
def series_at(record, time):
    if _input_slot(record):
        if "__cimba_input_int" in record.fields:
            def at_int(record, time):
                value = _series_at_draw(record_address(record), float(time))
                if record.status != 0:
                    _native_abandon()
                return int(value)
            return at_int
        if "__cimba_input_bool" in record.fields:
            def at_bool(record, time):
                value = _series_at_draw(record_address(record), float(time))
                if record.status != 0:
                    _native_abandon()
                return bool(value)
            return at_bool
        def at_float(record, time):
            value = _series_at_draw(record_address(record), float(time))
            if record.status != 0:
                _native_abandon()
            return value
        return at_float


@_record_method("now", _input_slot)
def series_now(record):
    if _input_slot(record):
        if "__cimba_input_int" in record.fields:
            def now_int(record):
                value = _series_now_draw(record_address(record))
                if record.status != 0:
                    _native_abandon()
                return int(value)
            return now_int
        if "__cimba_input_bool" in record.fields:
            def now_bool(record):
                value = _series_now_draw(record_address(record))
                if record.status != 0:
                    _native_abandon()
                return bool(value)
            return now_bool
        def now_float(record):
            value = _series_now_draw(record_address(record))
            if record.status != 0:
                _native_abandon()
            return value
        return now_float


@_record_method("remaining", _input_slot)
def input_remaining(record):
    if _input_slot(record):
        def implementation(record):
            if record.kind == 1:
                return -1
            if record.cursor >= record.length:
                return 0
            return int(record.length - record.cursor)
        return implementation


@overload(hold)
def model_hold(duration):
    def implementation(duration):
        return _native_hold(float(duration))
    return implementation


@overload(Process)
def process_from_address(address):
    if isinstance(address, types.Integer):
        def implementation(address):
            return process_from_pointer(address)
        return implementation


@overload(now)
def model_now():
    def implementation():
        return _native_time()
    return implementation


@overload(this_process)
def model_this_process():
    def implementation():
        pointer = _process_current()
        if pointer == 0:
            _native_abandon()
        return _process_handle(pointer)
    return implementation


@overload(suspend)
def model_suspend():
    def implementation():
        return _process_yield()
    return implementation


@overload(end_trial)
def model_end_trial():
    def implementation():
        _end_trial()
    return implementation


@overload_method(ProcessHandleType, "status")
def process_status(handle):
    def implementation(handle):
        return _process_status(handle.pointer)
    return implementation


@overload_method(ProcessHandleType, "timer_set")
def process_timer_set(handle, delay, signal):
    def implementation(handle, delay, signal):
        return _process_timer_set(handle.pointer, float(delay), int(signal))
    return implementation


@overload_method(ProcessHandleType, "resume")
def process_resume(handle, signal=0):
    def implementation(handle, signal=0):
        _process_resume(handle.pointer, int(signal))
    return implementation


@overload_method(ProcessHandleType, "interrupt")
def process_interrupt(handle, signal=-1, priority=0):
    def implementation(handle, signal=-1, priority=0):
        _process_interrupt(handle.pointer, int(signal), int(priority))
    return implementation


@overload_method(ProcessHandleType, "priority_set")
def process_priority_set(handle, priority):
    def implementation(handle, priority):
        _process_priority_set(handle.pointer, int(priority))
    return implementation


@overload_method(ProcessHandleType, "timers_clear")
def process_timers_clear(handle):
    def implementation(handle):
        _process_timers_clear(handle.pointer)
    return implementation


@overload(schedule)
def model_schedule(event, delay, priority=0):
    if isinstance(event, EventHandleType):
        def implementation(event, delay, priority=0):
            return _scheduled_handle(_schedule_event(
                event.callback, event.context, float(delay), int(priority)))
        return implementation


@overload(release)
def model_release(model):
    if _record_model_class(model) is not None:
        def implementation(model):
            _model_release(record_address(model))
        return implementation


@overload(is_dynamic)
def model_is_dynamic(model):
    if _record_model_class(model) is not None:
        def implementation(model):
            return bool(_model_is_dynamic(record_address(model)))
        return implementation


@overload_method(ScheduledHandleType, "cancel")
def scheduled_cancel(handle):
    def implementation(handle):
        return bool(_event_cancel(handle.handle))
    return implementation


@overload_method(ScheduledHandleType, "pending")
def scheduled_pending(handle):
    def implementation(handle):
        return bool(_event_pending(handle.handle))
    return implementation


def _container_handle(record) -> bool:
    return isinstance(record, types.Record) and "container_handle" in record.fields


def _fractional_handle(record) -> bool:
    return isinstance(record, types.Record) and "fractional_handle" in record.fields


def _level_handle(record) -> bool:
    return _container_handle(record) or _fractional_handle(record)


def _whole_amount(amount, method):
    """Container amounts are whole units; a float would be truncated."""
    if not isinstance(amount, (types.Integer, types.Omitted)):
        raise TypeError(f"Container.{method}() takes an int amount, got {amount}; "
                        "use FractionalContainer for fractional amounts")


_QUEUE_FIELDS = ("container_handle", "fractional_handle", "store_int_handle",
                 "store_float_handle", "priority_int_handle",
                 "priority_float_handle", "store_model_handle",
                 "priority_model_handle")


def _queue_handle(record) -> bool:
    return isinstance(record, types.Record) and any(
        name in record.fields for name in _QUEUE_FIELDS)


def _model_store_target(record):
    for marker, model_class in STORE_MODEL_TARGETS.items():
        if marker in record.fields:
            register_reachable_views(ClassSchema.of(model_class))
            return model_class
    return None


def _record_model_class(record):
    if not isinstance(record, types.Record):
        return None
    for marker, model_class in MODEL_RECORD_CLASSES.items():
        if marker in record.fields:
            return model_class
    return None


@lru_cache(maxsize=512)
def _model_pointer_cast(record_type):
    pointer_type = types.CPointer(record_type)

    @intrinsic
    def cast(typing_context, address):
        if not isinstance(address, types.Integer):
            return None

        def codegen(context, builder, signature, arguments):
            return builder.inttoptr(
                arguments[0], context.get_value_type(pointer_type))

        return pointer_type(address), codegen

    return cast


@_record_method("put", _queue_handle)
def queue_put(record, value, priority=0):
    if _container_handle(record):
        _whole_amount(value, "put")
        def implementation(record, value, priority=0):
            _native_container_put(record.container_handle, value)
        return implementation
    if _fractional_handle(record):
        def implementation(record, value, priority=0):
            return _native_fractional_put(record.fractional_handle, float(value))
        return implementation
    if "store_int_handle" in record.fields:
        def implementation(record, value, priority=0):
            _store_put_int(record.store_int_handle, int(value))
        return implementation
    if "store_float_handle" in record.fields:
        def implementation(record, value, priority=0):
            _store_put_float(record.store_float_handle, float(value))
        return implementation
    if "priority_int_handle" in record.fields:
        def implementation(record, value, priority=0):
            _priority_put_int(record.priority_int_handle, int(value), int(priority))
        return implementation
    if "priority_float_handle" in record.fields:
        def implementation(record, value, priority=0):
            _priority_put_float(record.priority_float_handle, float(value), int(priority))
        return implementation
    if "store_model_handle" in record.fields:
        actual = _record_model_class(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("Store value must be a model of its declared type")
        def implementation(record, value, priority=0):
            _store_put_model(record.store_model_handle, record_address(value))
        return implementation
    if "priority_model_handle" in record.fields:
        actual = _record_model_class(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("PriorityStore value must be a model of its declared type")
        def implementation(record, value, priority=0):
            _priority_put_model(record.priority_model_handle,
                                record_address(value), int(priority))
        return implementation


def _priority_handle(record):
    return isinstance(record, types.Record) and any(
        name in record.fields for name in (
            "priority_int_handle", "priority_float_handle",
            "priority_model_handle"))


@_record_method("enqueue", _priority_handle)
def priority_enqueue(record, value, priority=0):
    if "priority_model_handle" in record.fields:
        actual = _record_model_class(value)
        target = _model_store_target(record)
        if actual is None or target is None or not issubclass(actual, target):
            raise TypeError("PriorityStore value must match its model type")
        def implementation(record, value, priority=0):
            return _priority_enqueue_model(record.priority_model_handle,
                                           record_address(value), int(priority))
        return implementation


@_record_method("cancel", _priority_handle)
def priority_cancel(record, handle):
    if "priority_model_handle" in record.fields:
        def implementation(record, handle):
            return bool(_priority_cancel(record.priority_model_handle,
                                         int(handle)))
        return implementation


@_record_method("position", _priority_handle)
def priority_position(record, handle):
    if "priority_model_handle" in record.fields:
        def implementation(record, handle):
            return _priority_position(record.priority_model_handle, int(handle))
        return implementation


@_record_method("length", _queue_handle)
def queue_length(record):
    if "priority_model_handle" in record.fields:
        def implementation(record):
            return _priority_length(record.priority_model_handle)
        return implementation
    if "store_model_handle" in record.fields:
        def implementation(record):
            return _store_length(record.store_model_handle)
        return implementation


@_record_method("get", _queue_handle)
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
    if "store_int_handle" in record.fields:
        def get_store_int(record, amount=0):
            return _store_get_int(record.store_int_handle)
        return get_store_int
    if "store_float_handle" in record.fields:
        def get_store_float(record, amount=0):
            return _store_get_float(record.store_float_handle)
        return get_store_float
    if "priority_int_handle" in record.fields:
        def get_priority_int(record, amount=0):
            return _priority_get_int(record.priority_int_handle)
        return get_priority_int
    if "priority_float_handle" in record.fields:
        def get_priority_float(record, amount=0):
            return _priority_get_float(record.priority_float_handle)
        return get_priority_float
    if "store_model_handle" in record.fields:
        target = _model_store_target(record)
        item_type = from_dtype(RecordLayout.of(ClassSchema.of(target)).dtype)
        cast = type_cast(Any, _model_pointer_cast(item_type))
        def get_store_model(record, amount=0):
            return carray(cast(_store_get_model(record.store_model_handle)), 1)[0]
        return get_store_model
    if "priority_model_handle" in record.fields:
        target = _model_store_target(record)
        item_type = from_dtype(RecordLayout.of(ClassSchema.of(target)).dtype)
        cast = type_cast(Any, _model_pointer_cast(item_type))
        def get_priority_model(record, amount=0):
            return carray(cast(_priority_get_model(record.priority_model_handle)), 1)[0]
        return get_priority_model


@_record_method("mean_level", _level_handle)
def container_mean_level(record):
    if _container_handle(record):
        def implementation(record):
            return _native_container_mean(record.container_handle)
        return implementation
    if _fractional_handle(record):
        def implementation(record):
            return _native_fractional_mean(record.fractional_handle)
        return implementation


@_record_method("max_level", _level_handle)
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


@_record_method("round", _fractional_handle)
def fractional_round(record, amount):
    def implementation(record, amount):
        return _native_fractional_round(record.fractional_handle, float(amount))
    return implementation


@_record_method("level", _level_handle)
def container_level(record):
    if _container_handle(record):
        def implementation(record):
            return _native_container_level(record.container_handle)
        return implementation
    if _fractional_handle(record):
        def implementation(record):
            return _native_fractional_level(record.fractional_handle)
        return implementation


def _resource_handle(record) -> bool:
    return isinstance(record, types.Record) and "resource_handle" in record.fields


def _request_ranked(priority, method) -> bool:
    """Whether a request has an explicit priority; ``None`` tracks the process."""
    if priority is None or isinstance(priority, (types.NoneType, types.Omitted)):
        return False
    if isinstance(priority, types.Integer):
        return True
    name = method if "." in method else f"Resource.{method}"
    raise TypeError(f"{name}() takes an int or None priority, got {priority}")


@_record_method("acquire", _resource_handle)
def resource_acquire(record, amount=1, priority=None):
    if not _resource_handle(record):
        return None
    if _request_ranked(priority, "acquire"):
        def ranked(record, amount=1, priority=None):
            return _native_resource_acquire_ranked(
                record.resource_handle, int(amount), int(priority))
        return ranked

    def implementation(record, amount=1, priority=None):
        return _native_resource_acquire(record.resource_handle, int(amount))
    return implementation


@intrinsic
def native_acquire_any(typing_context, resources, ranked, rank):
    """Call cpy_resource_acquire_any with the addresses of the members' handles.

    A tuple's are put in a stack array. A ``list[cb.Ref[cb.Resource]]`` view
    already is such an array, its pointer table, so it is passed as it is:
    no copy, and the length is the list's at run time.
    """
    is_list = (isinstance(resources, CollectionViewType) and
               _resource_handle(resources.element))
    if not (is_list or isinstance(resources, types.BaseTuple)) or not isinstance(
            ranked, types.Integer) or not isinstance(rank, types.Integer):
        return None

    def codegen(context, builder, signature, arguments):
        members, flag, value = arguments
        intp = context.get_value_type(types.intp)
        i64 = ir.IntType(64)
        if is_list:
            view = cgutils.create_struct_proxy(resources)(context, builder, value=members)
            array = builder.inttoptr(view.data, intp.as_pointer())
            length = view.length
        else:
            tuple_type: Any = resources
            array = cgutils.alloca_once(builder, intp, size=len(tuple_type))
            for position, element in enumerate(tuple_type):
                record = builder.extract_value(members, position)
                base = builder.bitcast(record, ir.IntType(8).as_pointer())
                address = builder.gep(base, [ir.Constant(
                    ir.IntType(32), element.offset("resource_handle"))])
                builder.store(builder.ptrtoint(address, intp), builder.gep(
                    array, [ir.Constant(ir.IntType(32), position)]))
            length = ir.Constant(i64, len(tuple_type))
        function = cgutils.get_or_insert_function(
            builder.module, ir.FunctionType(i64, [intp.as_pointer(), i64, i64, i64]),
            "cpy_resource_acquire_any")
        return builder.call(function, [
            array, length,
            context.cast(builder, flag, ranked, types.uint64),
            context.cast(builder, value, rank, types.int64)])

    return types.int64(resources, ranked, rank), codegen


_acquire_any = type_cast(Any, native_acquire_any)


@overload(acquire_any)
def model_acquire_any(resources, priority=None):
    tuple_form = (isinstance(resources, types.BaseTuple) and len(resources) > 0 and
                  all(_resource_handle(member) for member in resources))
    list_form = (isinstance(resources, CollectionViewType) and
                 _resource_handle(resources.element))
    if not (tuple_form or list_form):
        raise TypeError("acquire_any() takes a nonempty tuple of Resources, such as "
                        "(self.clerks, self.seniors), or a list[cb.Ref[cb.Resource]] "
                        f"field, such as self.pool.resources, got {resources}")
    if _request_ranked(priority, "cb.acquire_any"):
        def ranked(resources, priority=None):
            return _acquire_any(resources, 1, int(priority))
        return ranked

    def implementation(resources, priority=None):
        return _acquire_any(resources, 0, 0)
    return implementation


@_record_method("preempt", _resource_handle)
def resource_preempt(record, amount=1, priority=None):
    if not _resource_handle(record):
        return None
    if _request_ranked(priority, "preempt"):
        def ranked(record, amount=1, priority=None):
            return _native_resource_preempt_ranked(
                record.resource_handle, int(amount), int(priority))
        return ranked

    def implementation(record, amount=1, priority=None):
        return _native_resource_preempt(record.resource_handle, int(amount))
    return implementation


@_record_method("held", _resource_handle)
def resource_held(record, process):
    if _resource_handle(record) and isinstance(process, ProcessHandleType):
        def implementation(record, process):
            return _native_resource_held(record.resource_handle, process.pointer)
        return implementation


@_record_method("release", _resource_handle)
def resource_release(record, amount=1):
    if _resource_handle(record):
        def implementation(record, amount=1):
            _native_resource_release(record.resource_handle, int(amount))
        return implementation


@_record_method("mean_in_use", _resource_handle)
def resource_mean(record):
    if _resource_handle(record):
        def implementation(record):
            return _native_resource_mean(record.resource_handle)
        return implementation


@_record_method("available", _resource_handle)
def resource_available(record):
    if _resource_handle(record):
        def implementation(record):
            return _native_resource_available(record.resource_handle)
        return implementation


@_record_method("capacity", _resource_handle)
def resource_capacity(record):
    if _resource_handle(record):
        def implementation(record):
            return _native_resource_capacity(record.resource_handle)
        return implementation


@_record_method("mean_capacity", _resource_handle)
def resource_mean_capacity(record):
    if _resource_handle(record):
        def implementation(record):
            return _native_resource_mean_capacity(record.resource_handle)
        return implementation


@_record_method("utilization", _resource_handle)
def resource_utilization(record):
    if _resource_handle(record):
        def implementation(record):
            return _native_resource_utilization(record.resource_handle)
        return implementation


_CAPACITY_MODES = {"finish": 0, "preempt": 1}


def _capacity_mode(mode) -> int:
    """The literal ``mode`` of set_capacity as the native preempt flag."""
    if isinstance(mode, str):
        value = mode  # the default, left out of the call
    elif isinstance(mode, types.Omitted):
        value = mode.value
    elif isinstance(mode, types.StringLiteral):
        value = mode.literal_value
    else:
        raise TypeError("Resource.set_capacity() takes mode as a string "
                        "literal, 'finish' or 'preempt'")
    if value not in _CAPACITY_MODES:
        raise TypeError(f"Resource.set_capacity() mode must be 'finish' or "
                        f"'preempt', got {value!r}")
    return _CAPACITY_MODES[value]


@_record_method("set_capacity", _resource_handle, prefer_literal=True)
def resource_set_capacity(record, capacity, mode="finish"):
    if not _resource_handle(record):
        return None
    if not isinstance(capacity, types.Integer):
        raise TypeError(f"Resource.set_capacity() takes an int capacity, "
                        f"got {capacity}")
    preempt = _capacity_mode(mode)

    def implementation(record, capacity, mode="finish"):
        _native_resource_set_capacity(record.resource_handle, int(capacity),
                                      preempt)
    return implementation


@intrinsic
def _dataset_record_many(typingctx, handle, values):
    if not isinstance(values, types.BaseTuple) or not all(
        isinstance(t, (types.Integer, types.Float)) for t in values):
        return
    sig = types.void(handle, values)
    def codegen(context, builder, signature, args):
        n = len(values)
        storage = cgutils.alloca_once(builder, ir.ArrayType(ir.DoubleType(), max(1, n)))
        zero = ir.Constant(ir.IntType(32), 0)
        for i, dtype in enumerate(values):
            value = builder.extract_value(args[1], i)
            value = context.cast(builder, value, dtype, types.float64)
            ptr = builder.gep(storage, [zero, ir.Constant(ir.IntType(32), i)])
            builder.store(value, ptr)
        fnty = ir.FunctionType(ir.IntType(64), [ir.IntType(8).as_pointer(),
                                              ir.DoubleType().as_pointer(), ir.IntType(64)])
        fn = cgutils.get_or_insert_function(builder.module, fnty, "cmb_dataset_add_many")
        builder.call(fn, [builder.inttoptr(args[0], ir.IntType(8).as_pointer()),
                         builder.bitcast(storage, ir.DoubleType().as_pointer()),
                         ir.Constant(ir.IntType(64), n)])
        return context.get_dummy_value()
    return sig, codegen


_native_dataset_reserve = types.ExternalFunction(
    "cmb_dataset_reserve", types.void(types.intp, types.uint64))
_native_dataset_add_many = types.ExternalFunction(
    "cmb_dataset_add_many", types.uint64(types.intp, types.intp, types.uint64))


def _dataset_handle(record) -> bool:
    return isinstance(record, types.Record) and "dataset_handle" in record.fields


@_record_method("record", _dataset_handle)
def dataset_record(record, value):
    if _dataset_handle(record):
        def implementation(record, value):
            _native_dataset_add(record.dataset_handle, float(value))
        return implementation


@_record_method("record_many", _dataset_handle)
def dataset_record_many(record, values):
    if isinstance(values, types.BaseTuple):
        def implementation(record, values):
            _dataset_record_many(record.dataset_handle, values)
        return implementation
    if isinstance(values, types.Array) and values.ndim == 1 and values.layout == "C" and values.dtype == types.float64:
        def implementation(record, values):
            _native_dataset_add_many(record.dataset_handle, values.ctypes.data, len(values))
        return implementation


@_record_method("reserve", _dataset_handle)
def dataset_reserve(record, capacity):
    if isinstance(capacity, types.Integer):
        def implementation(record, capacity):
            if capacity < 0:
                raise ValueError("capacity must be nonnegative")
            _native_dataset_reserve(record.dataset_handle, capacity)
        return implementation


@_record_method("sample_mean", _dataset_handle)
def dataset_mean(record):
    if _dataset_handle(record):
        def implementation(record):
            return _native_dataset_mean(record.dataset_handle)
        return implementation


@_record_method("sample_count", _dataset_handle)
def dataset_count(record):
    if _dataset_handle(record):
        def implementation(record):
            return _native_dataset_count(record.dataset_handle)
        return implementation


@_record_method("sample_max", _dataset_handle)
def dataset_max(record):
    if _dataset_handle(record):
        def implementation(record):
            return _native_dataset_max(record.dataset_handle)
        return implementation


def _condition_handle(record) -> bool:
    return isinstance(record, types.Record) and "condition_handle" in record.fields


@_record_method("wait_until", _condition_handle)
def condition_wait(record, predicate, timeout=inf):
    if isinstance(predicate, PredicateHandleType):
        def implementation(record, predicate, timeout=inf):
            return bool(_condition_wait(record.condition_handle, predicate.callback,
                                        predicate.context, float(timeout)))
        return implementation


@_record_method("signal", _condition_handle)
def condition_signal(record):
    def implementation(record):
        _condition_signal(record.condition_handle)
    return implementation
