"""Direct lowering for public operations backed by a single native call.

The Python signature supplies argument names and default values. The native
signature supplies scalar conversions. This avoids compiling a separate
Numba helper for every combination of literal, argument and handle types.

Every integer that model code can see is an ``int64``: Numba unifies ``int64``
with ``uint64`` to ``float64``. The engine counts in ``uint64``, so an unsigned
result is converted here, once, on its way out of the native call.
"""

from __future__ import annotations

import inspect

from llvmlite import ir
from numba import types

from cimba.engine.symbols import native_signature
from .handles import handle_field
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, cgutils, infer_getattr, infer_global, intrinsic,
    lower_builtin, native_function, signature,
)

_INT64_MAX = 2**63 - 1

# These calls always convert arguments to fixed scalar ABI types. A closure
# parameter used here cannot select a different overload by its literal value.
scalar_functions: set = set()


def _signed_type(native):
    """The type model code sees for a native result."""
    return types.int64 if native == types.uint64 else native


def _signed_value(builder, value, native):
    """A count as int64. One beyond its range, such as the UINT64_MAX the engine
    uses for "unlimited", becomes the largest int64 rather than -1."""
    if native != types.uint64:
        return value
    largest = ir.Constant(value.type, _INT64_MAX)
    return builder.select(builder.icmp_unsigned(">", value, largest), largest, value)


@intrinsic
def signed_count(typing_context, value):
    """Convert a native count in an overload written in Python.

    Not for handles: a changed handle would name something else.
    """
    if value != types.uint64:
        return None

    def codegen(context, builder, sig, args):
        return _signed_value(builder, args[0], types.uint64)

    return types.int64(value), codegen


def _accepts(context, public, expected, args, keywords):
    bound = public.bind(*args, **keywords)
    for name, target in zip(public.parameters, expected, strict=True):
        if name in bound.arguments and context.can_convert(bound.arguments[name], target) is None:
            return False
    return True


def scalar_call(function, native, *, order=None):
    """Register a scalar function with an optional argument permutation."""
    scalar_functions.add(function)
    public = inspect.signature(function)
    returns = native.sig.return_type
    sig = native.sig.replace(pysig=public, return_type=_signed_type(returns))
    if order is not None:
        # LLVM receives the arguments in native order. Numba casts them in
        # public argument order, before lowering the call.
        sig = sig.replace(args=tuple(sig.args[order.index(i)] for i in range(len(order))))

    @infer_global(function)
    class ScalarCall(AbstractTemplate):
        def generic(self, args, kws):
            if _accepts(self.context, public, sig.args, args, kws):
                return sig

    @lower_builtin(function, *sig.args)
    def lower(context, builder, sig, args):
        if order is not None:
            args = [args[i] for i in order]
        result = builder.call(native_function(builder, native.symbol), args)
        if sig.return_type is types.none:
            return context.get_dummy_value()
        return _signed_value(builder, result, returns)


def native_method(method, symbol, result_type, codegen, *, receiver: type = types.Record):
    """Bind a method where result_type returns a Numba type for the record."""
    name = method.__name__
    public = inspect.signature(method)
    parameters = native_signature(symbol).args[1:] if symbol else ()
    # Several handle types share a public method, e.g. Store[int].get and
    # Store[float].get. Keep the lowering specific to this binding.
    call_key = ("cimba.native", method, receiver, codegen)

    @infer_getattr
    class Method(AttributeTemplate):
        key = receiver

        def generic_resolve(self, record, attr):
            if attr != name:
                return None
            returns = result_type(record)
            if returns is None:
                return None

            class Call(AbstractTemplate):
                key = call_key

                def generic(self, args, kws):
                    expected = (record, *parameters)
                    if _accepts(self.context, public, expected, (record, *args), kws):
                        sig = signature(returns, *expected)
                        return sig.replace(pysig=public).as_method()

            return types.BoundFunction(Call, record)

    @lower_builtin(call_key, receiver, *parameters)
    def lower(context, builder, sig, args):
        function = native_function(builder, symbol) if symbol else None
        return codegen(context, builder, sig, args, function)


def handle_call(handle, method, symbol, *, discard=False):
    """Pass the entity pointer held in a handle to its native operation."""
    native = native_signature(symbol).return_type
    returns = types.none if discard else _signed_type(native)

    def invoke(context, builder, sig, args, function):
        offset = sig.args[0].offset(handle)
        location = cgutils.get_record_member(builder, args[0], offset, function.args[0].type)
        result = builder.call(function, [builder.load(location), *args[1:]])
        if returns is types.none:
            return context.get_dummy_value()
        return _signed_value(builder, result, native)

    def result_type(record):
        return returns if handle_field(record) == handle else None

    native_method(method, symbol, result_type, invoke)
