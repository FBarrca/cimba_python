"""Typed, source-independent views over a common native input slot."""

from __future__ import annotations

import operator
from typing import cast

from llvmlite import ir
from numba import from_dtype, types

from cimba.engine.abi import (
    INPUT_DISTRIBUTION, INPUT_ONNX, INPUT_REPLAY, INPUT_SLOT, InputElement, InputStatus,
)
from cimba.modeling import Input, Series
from .arrays import ArrayViewType
from .calls import native_method
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, cgutils, infer_getattr, infer_global,
    lower_builtin, models, native_function, register_model, signature,
)


class InputView(types.Type):
    """Opaque pointer. A literal subscript must never index a NumPy record's fields."""

    def __init__(self, kind: str, element):
        self.kind = kind
        self.element = element
        super().__init__(name=f"{kind}[{element}]")


register_model(InputView)(models.OpaqueModel)

_ELEMENTS = {types.float64: InputElement.FLOAT, types.int64: InputElement.INT,
             types.boolean: InputElement.BOOL}
_SLOT = cast(types.Record, from_dtype(INPUT_SLOT))


def _member(context, builder, slot, name):
    typ = _SLOT.typeof(name)
    address = builder.gep(slot, [ir.Constant(ir.IntType(32), _SLOT.offset(name))])
    return builder.load(builder.bitcast(address, context.get_data_type(typ).as_pointer()))


def _check_status(context, builder, slot):
    # The worker inspects the failed slot after abandonment to decide whether
    # to report a failure or ask for a longer row.
    status = _member(context, builder, slot, "status")
    ok = context.get_constant(types.uint32, int(InputStatus.OK))
    with builder.if_then(builder.icmp_unsigned("!=", status, ok), likely=False):
        builder.call(native_function(builder, "cimba_trial_abandon"), [])
        builder.unreachable()


def _draw(context, builder, sig, args, function):
    slot = builder.bitcast(args[0], function.args[0].type)
    result = builder.call(function, [slot, *args[1:]])
    # A standalone njit caller reads a raw slot and checks its own status.
    if isinstance(sig.args[0], InputView):
        _check_status(context, builder, slot)
    return context.cast(builder, result, types.float64, sig.return_type)


def _remaining(context, builder, sig, args, function):
    slot = args[0]
    kind = _member(context, builder, slot, "kind")
    length = _member(context, builder, slot, "length")
    cursor = _member(context, builder, slot, "cursor")
    unlimited = builder.or_(
        builder.icmp_unsigned("==", kind, ir.Constant(kind.type, INPUT_DISTRIBUTION)),
        builder.or_(builder.icmp_unsigned("==", kind, ir.Constant(kind.type, INPUT_ONNX)),
                    builder.icmp_unsigned("==", kind, ir.Constant(kind.type, INPUT_REPLAY))))
    left = builder.select(builder.icmp_unsigned("<", cursor, length),
                          builder.sub(length, cursor), ir.Constant(length.type, 0))
    return builder.select(unlimited, ir.Constant(length.type, -1), left)


def _sequence_method(view, attr, element):
    if attr not in ("next", "fill", "predict", "predict_into", "predict_proba"):
        return None
    writes_array = attr in ("fill", "predict_into", "predict_proba")

    class Call(AbstractTemplate):
        key = getattr(Input, attr)

        def generic(self, args, kws):
            if kws:
                raise TypeError(f"Input.{attr}: pass arguments by position")
            if view == _SLOT and args:
                raise TypeError("predicted inputs require a running model")
            if writes_array:
                target = args[0] if args else None
                matching = isinstance(target, ArrayViewType) and target.element == element
                if attr == "predict_proba" and (element != types.float64 or not matching):
                    raise TypeError("Input.predict_proba requires a cb.Input[float] "
                                    "and a cb.Array[float] destination")
                if not matching:
                    raise TypeError(f"Input.{attr} expects a cb.Array matching the input type")
            features = args[1:] if writes_array else args
            # Only next() and fill(array) may draw from a sequence. Their
            # original forms with features still lower to the same predictors.
            if attr not in ("next", "fill") and not features:
                raise TypeError(f"Input.{attr} requires at least one feature")
            for feature in features:
                if isinstance(feature, ArrayViewType) and feature.element in _ELEMENTS:
                    continue
                if not isinstance(feature, (types.Integer, types.Float, types.Boolean)):
                    raise TypeError(f"Input.{attr}: expected a numeric feature or cb.Array, "
                                    f"got {feature}")
            return signature(types.none if writes_array else element, *args, recvr=view)

    return types.BoundFunction(Call, view)


@infer_getattr
class SequenceMethods(AttributeTemplate):
    key = InputView

    def generic_resolve(self, view, attr):
        if view.kind == "input":
            return _sequence_method(view, attr, view.element)


@infer_getattr
class RawSequenceMethods(AttributeTemplate):
    """Low-level njit callers may read a raw ABI slot as a float sequence."""

    key = types.Record

    def generic_resolve(self, view, attr):
        if attr == "next" and view == _SLOT:
            return _sequence_method(view, attr, types.float64)


def _scalar_feature(context, builder, kind, value):
    """Match the native element widths without rounding integers through a float."""
    if isinstance(kind, types.Boolean):
        return builder.zext(value, ir.IntType(8)), InputElement.BOOL
    if isinstance(kind, types.Float):
        return context.cast(builder, value, kind, types.float64), InputElement.FLOAT
    if kind.signed:
        return context.cast(builder, value, kind, types.int64), InputElement.INT
    return context.cast(builder, value, kind, types.uint64), InputElement.UINT


def _features(context, builder, kinds, values):
    """Emit the signature once. Only a scalar or array slot address is dynamic."""
    pointer = ir.IntType(8).as_pointer()
    i64 = ir.IntType(64)
    count = ir.Constant(i64, len(kinds))
    if not kinds:
        return ir.Constant(pointer, None), ir.Constant(pointer, None), count
    layout = bytearray()
    arguments = cgutils.alloca_once(builder, i64, size=len(kinds))
    for i, (kind, value) in enumerate(zip(kinds, values)):
        array = isinstance(kind, ArrayViewType)
        if array:
            word, element = value, _ELEMENTS[kind.element]
        else:
            word, element = _scalar_feature(context, builder, kind, value)
        layout.extend((element, array))  # cpy_feature_type
        address = builder.gep(arguments, [ir.Constant(i64, i)])
        builder.store(word, builder.bitcast(address, word.type.as_pointer()))
    descriptor = context.insert_const_bytes(builder.module, bytes(layout))
    return descriptor, builder.bitcast(arguments, pointer), count


@lower_builtin(Input.next, types.Record, types.VarArg(types.Any))
@lower_builtin(Input.predict, InputView, types.VarArg(types.Any))
@lower_builtin(Input.next, InputView, types.VarArg(types.Any))
def _next(context, builder, sig, args):
    if len(args) == 1:
        return _draw(context, builder, sig, args, native_function(builder, "cpy_input_next"))
    features = _features(context, builder, sig.args[1:], args[1:])
    element = ir.Constant(ir.IntType(32), int(_ELEMENTS[sig.return_type]))
    # A prediction cannot request a longer row. The native call handles failures.
    result = builder.call(native_function(builder, "cpy_input_predict"),
                          [args[0], *features, element])
    return context.cast(builder, result, types.float64, sig.return_type)


@lower_builtin(Input.predict_proba, InputView, ArrayViewType, types.VarArg(types.Any))
def _predict_proba(context, builder, sig, args):
    return _fill(context, builder, sig, args, probabilities=True)


@lower_builtin(Input.predict_into, InputView, ArrayViewType, types.VarArg(types.Any))
@lower_builtin(Input.fill, InputView, ArrayViewType, types.VarArg(types.Any))
def _fill(context, builder, sig, args, probabilities=False):
    slot, target, *values = args
    features = _features(context, builder, sig.args[2:], values)
    element = ir.Constant(ir.IntType(32), int(_ELEMENTS[sig.args[1].element]))
    proba = ir.Constant(ir.IntType(32), int(probabilities))
    builder.call(native_function(builder, "cpy_input_fill"), [slot, target, *features, element, proba])
    if not values:
        _check_status(context, builder, slot)
    return context.get_dummy_value()


def _series(view):
    return view.element if view.kind == "series" else None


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
