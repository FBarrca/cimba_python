"""Typed, source-independent views over a common native input slot."""

from __future__ import annotations

import operator
from typing import cast

from llvmlite import ir
from numba import from_dtype, types

from cimba.engine.abi import INPUT_DISTRIBUTION, INPUT_SLOT, InputStatus
from cimba.modeling import Input, Series
from cimba.schema import INPUT_KINDS
from .calls import native_method
from .numba_compat import (
    AbstractTemplate, infer_global, lower_builtin, lower_getattr, models,
    native_function, register_model,
)


class InputView(types.Type):
    """Opaque pointer. A literal subscript must never index a NumPy record's fields."""

    def __init__(self, kind: str, element):
        self.kind = kind
        self.element = element
        super().__init__(name=f"{kind}[{element}]")


register_model(InputView)(models.OpaqueModel)

_SCALARS = {float: types.float64, int: types.int64, bool: types.boolean}
_VIEWS = {(kind, scalar): InputView(kind, element)
          for kind in INPUT_KINDS for scalar, element in _SCALARS.items()}
_SLOT = cast(types.Record, from_dtype(INPUT_SLOT))


def input_type(field):
    return _VIEWS[field.kind, field.value_type]


def register_input_view(parent, name, offset):
    @lower_getattr(parent, name)
    def lower(context, builder, typ, value):
        base = builder.bitcast(value, ir.IntType(8).as_pointer())
        return builder.gep(base, [ir.Constant(ir.IntType(32), offset)])


def _member(context, builder, slot, name):
    typ = _SLOT.typeof(name)
    address = builder.gep(slot, [ir.Constant(ir.IntType(32), _SLOT.offset(name))])
    return builder.load(builder.bitcast(address, context.get_data_type(typ).as_pointer()))


def _draw(context, builder, sig, args, function):
    slot = builder.bitcast(args[0], function.args[0].type)
    result = builder.call(function, [slot, *args[1:]])
    # The worker inspects the failed slot after abandonment to decide whether
    # to report a failure or ask for a longer row.
    status = _member(context, builder, slot, "status")
    ok = context.get_constant(types.uint32, int(InputStatus.OK))
    with builder.if_then(builder.icmp_unsigned("!=", status, ok), likely=False):
        builder.call(native_function(builder, "cimba_trial_abandon"), [])
    return context.cast(builder, result, types.float64, sig.return_type)


def _remaining(context, builder, sig, args, function):
    slot = args[0]
    kind = _member(context, builder, slot, "kind")
    length = _member(context, builder, slot, "length")
    cursor = _member(context, builder, slot, "cursor")
    unlimited = builder.icmp_unsigned("==", kind, ir.Constant(kind.type, INPUT_DISTRIBUTION))
    left = builder.select(builder.icmp_unsigned("<", cursor, length),
                          builder.sub(length, cursor), ir.Constant(length.type, 0))
    return builder.select(unlimited, ir.Constant(length.type, -1), left)


def _sequence(view):
    return view.element if view.kind == "input" else None


def _series(view):
    return view.element if view.kind == "series" else None


# A raw ABI slot can also be used as a float sequence by low-level njit callers.
native_method(Input.next, "cpy_input_next",
              lambda record: types.float64 if record == _SLOT else None, _draw)
native_method(Input.next, "cpy_input_next", _sequence, _draw, receiver=InputView)
native_method(Input.remaining, None,
              lambda view: types.int64 if view.kind == "input" else None,
              _remaining, receiver=InputView)
native_method(Series.at, "cpy_series_at", _series, _draw, receiver=InputView)
native_method(Series.now, "cpy_series_now", _series, _draw, receiver=InputView)


@infer_global(operator.getitem)
class IndexedGet(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 2 and isinstance(args[0], InputView):
            view, index = args
            if view.kind != "indexed":
                raise TypeError("only IndexedInput supports subscripting")
            if not isinstance(index, (types.Integer, types.IntEnumMember)):
                raise TypeError("IndexedInput requires an integer index")
            return view.element(view, index)


@lower_builtin(operator.getitem, InputView, types.Any)
def indexed_get(context, builder, sig, args):
    index = context.cast(builder, args[1], sig.args[1], types.int64)
    return _draw(context, builder, sig, [args[0], index],
                 native_function(builder, "cpy_indexed_get"))
