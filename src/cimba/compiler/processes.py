"""Process control, event scheduling and logging in compiled methods."""

from __future__ import annotations

import numpy as np
from numba import types

from cimba.engine.symbols import external
from cimba.modeling import (
    Process, end_trial, hold, is_dynamic, log, now, release, schedule, suspend, this_process,
)
from .calls import scalar_call
from .handles import record_address
from .numba_compat import cgutils, intrinsic, overload, overload_method
from .views import (
    EventHandleType, PROCESS_HANDLE, ProcessHandleType, SCHEDULED_HANDLE,
    ScheduledHandleType, model_class_of,
)

_native_abandon = external("cimba_trial_abandon")
_schedule_event = external("cpy_schedule_event")
_event_cancel = external("cpy_schedule_cancel")
_event_pending = external("cpy_schedule_pending")
_model_release = external("cpy_model_release")
_model_is_dynamic = external("cpy_model_is_dynamic")
_process_current = external("cpy_process_current")
_process_status = external("cpy_process_status")
_process_timer_set = external("cpy_process_timer_set")
_process_resume = external("cpy_process_resume")
_process_interrupt = external("cpy_process_interrupt")
_process_priority_set = external("cmb_process_priority_set")
_process_timers_clear = external("cmb_process_timers_clear")
_log_message = external("cpy_logger_user_msg")
_log_value = external("cpy_logger_user_f64")


scalar_call(now, external("cmb_time"))
scalar_call(hold, external("cpy_process_hold"))
scalar_call(suspend, external("cpy_process_yield"))
scalar_call(end_trial, external("cpy_end_trial"))


@intrinsic
def _message_address(typing_context, text):
    if not isinstance(text, types.StringLiteral):
        return None

    def codegen(context, builder, signature, arguments):
        message = context.insert_const_string(builder.module, text.literal_value)
        return builder.ptrtoint(message, context.get_value_type(types.intp))

    return types.intp(text), codegen


@overload(log, prefer_literal=True)
def model_log(flags, message, value=None):
    if not isinstance(message, types.StringLiteral):
        return None
    text = message.literal_value
    if value is None or isinstance(value, (types.NoneType, types.Omitted)):
        def implementation(flags, message, value=None):
            _log_message(flags, _message_address(text))
    else:
        def implementation(flags, message, value=None):
            _log_value(flags, _message_address(text), float(value))  # pyright: ignore[reportArgumentType]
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


@overload(Process)
def process_from_address(address):
    if isinstance(address, types.Integer):
        def implementation(address):
            return process_from_pointer(address)
        return implementation


@overload(this_process)
def model_this_process():
    def implementation():
        pointer = _process_current()
        if pointer == 0:
            _native_abandon()
        return process_from_pointer(pointer)
    return implementation


@overload_method(ProcessHandleType, "status")
def process_status(handle):
    def implementation(handle):
        return _process_status(handle.pointer)
    return implementation


@overload_method(ProcessHandleType, "timer_set")
def process_timer_set(handle, delay, signal):
    def implementation(handle, delay, signal):
        # A timer handle is a running count: the same bits, never clamped
        return np.int64(_process_timer_set(handle.pointer, float(delay), int(signal)))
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
            return scheduled_from_id(_schedule_event(
                event.callback, event.context, float(delay), int(priority)))
        return implementation


@overload(release)
def model_release(model):
    if model_class_of(model) is not None:
        def implementation(model):
            _model_release(record_address(model))
        return implementation


@overload(is_dynamic)
def model_is_dynamic(model):
    if model_class_of(model) is not None:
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
