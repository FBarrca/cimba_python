"""Typed sequence and time-series operations on an input record."""

from __future__ import annotations

from numba import from_dtype, types

from cimba.engine.abi import (
    INPUT_DISTRIBUTION, INPUT_SLOT, INPUT_SLOT_BOOL, INPUT_SLOT_INT, InputStatus,
)
from cimba.modeling import Input, Series
from .calls import native_method
from .handles import record_method
from .numba_compat import cgutils, native_function


_INPUT_TYPES = {
    from_dtype(INPUT_SLOT): types.float64,
    from_dtype(INPUT_SLOT_INT): types.int64,
    from_dtype(INPUT_SLOT_BOOL): types.boolean,
}


def _input_slot(record) -> bool:
    return record in _INPUT_TYPES


def _draw(context, builder, sig, args, function):
    slot = builder.bitcast(args[0], function.args[0].type)
    result = builder.call(function, [slot, *args[1:]])
    # The input slot owns its status even when a draw ended or exhausted a
    # trial. The native worker inspects it after abandonment to decide whether
    # to return a result, report a failure or ask for a longer row.
    record = sig.args[0]
    status_type = record.typeof("status")
    address = cgutils.get_record_member(
        builder, args[0], record.offset("status"), context.get_data_type(status_type))
    status = builder.load(address)
    ok = context.get_constant(status_type, int(InputStatus.OK))
    with builder.if_then(builder.icmp_unsigned("!=", status, ok), likely=False):
        builder.call(native_function(builder, "cimba_trial_abandon"), [])
    return context.cast(builder, result, types.float64, sig.return_type)


native_method(Input.next, "cpy_input_next", _INPUT_TYPES.get, _draw)
native_method(Series.at, "cpy_series_at", _INPUT_TYPES.get, _draw)
native_method(Series.now, "cpy_series_now", _INPUT_TYPES.get, _draw)


@record_method("remaining", _input_slot)
def input_remaining(record):
    if _input_slot(record):
        def implementation(record):
            if record.kind == INPUT_DISTRIBUTION:
                return -1
            if record.cursor >= record.length:
                return 0
            return int(record.length - record.cursor)
        return implementation
