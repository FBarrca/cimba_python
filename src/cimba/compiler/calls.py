"""Direct lowering for public operations backed by a single native call.

The Python signature supplies argument names and default values. The native
signature supplies scalar conversions. This avoids compiling a separate
Numba helper for every combination of literal, argument and handle types.
"""

from __future__ import annotations

import inspect

from numba import types

from cimba.engine.symbols import native_signature
from .handles import handle_field
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, cgutils, infer_getattr, infer_global,
    lower_builtin, native_function, signature,
)

# These calls always convert arguments to fixed scalar ABI types. A closure
# parameter used here cannot select a different overload by its literal value.
scalar_functions: set = set()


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
    sig = native.sig.replace(pysig=public)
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
        return result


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
    returns = types.none if discard else native_signature(symbol).return_type

    def invoke(context, builder, sig, args, function):
        offset = sig.args[0].offset(handle)
        location = cgutils.get_record_member(builder, args[0], offset, function.args[0].type)
        result = builder.call(function, [builder.load(location), *args[1:]])
        if returns is types.none:
            return context.get_dummy_value()
        return result

    def result_type(record):
        return returns if handle_field(record) == handle else None

    native_method(method, symbol, result_type, invoke)
