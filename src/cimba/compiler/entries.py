"""Emit native entry points for the engine alongside their implementations.

Each adapter calls the method's nopython implementation directly in the
same LLVM library. This permits inlining and avoids per-method Python and C
wrappers. Only the finalized library must outlive the resulting addresses.

Entry ABI, by role (``self`` is the record address):

    process          intptr_t f(intptr_t process, intptr_t self)   returns 0
    event, hook      void     f(intptr_t self)
    predicate        uint8_t  f(intptr_t self)
    solver method    void     f(intptr_t self, args...)     begins and solves
    function         ret      f(intptr_t self, args...)     float -> double,
                     int and IntEnum -> int64, bool -> uint8, model -> intptr_t
"""

from __future__ import annotations

from itertools import count
from typing import Any

from llvmlite import ir
from numba import types

from cimba.schema import ClassSchema
from .closures import CallbackBodies
from .numba_compat import ClassLibrary, call_method, cpu_target
from .solvers import SolverFillType, begin_fill, solve, solver_state

_I64 = ir.IntType(64)
_U8 = ir.IntType(8)
# Entry names share one JIT symbol table across all classes and redefinitions.
_serial = count()


def _abi_type(context, value_type) -> ir.Type:
    if value_type is types.none:
        return ir.VoidType()
    if value_type == types.boolean:
        return _U8
    if isinstance(value_type, types.Record):
        return _I64
    return context.get_value_type(value_type)


def _to_native(context, builder, value, value_type):
    if value_type == types.boolean:
        return builder.icmp_unsigned("!=", value, ir.Constant(_U8, 0))
    if isinstance(value_type, types.Record):
        return builder.inttoptr(value, context.get_value_type(value_type))
    return value


def _to_abi(builder, value, value_type):
    if value_type == types.boolean:
        return builder.zext(value, _U8)
    if isinstance(value_type, types.Record):
        return builder.ptrtoint(value, _I64)
    return value


class EntryModule:
    """Temporary builder for all of a class's native entry points."""

    def __init__(self, schema: ClassSchema):
        # Numba types target_context as its cached-property descriptor.
        self._context: Any = cpu_target.target_context
        self._name = f"cimba.entries.{next(_serial)}.{schema.cls.__qualname__}"
        self._module = self._context.create_module(self._name)
        self._symbols: dict[str, str] = {}
        self.library = ClassLibrary(self._context, self._name)
        self._bodies = CallbackBodies(schema)

    def add(self, name: str, method, signature, *, process: bool = False) -> None:
        context = self._context
        descriptor, constants = self._bodies.lower(self.library, context, method, signature)
        record, *arguments = signature.args
        problem = arguments.pop(0) if arguments and isinstance(
            arguments[0], SolverFillType) else None
        returns = types.intp if process else descriptor.restype
        parameters = [_I64] * (2 if process else 1)
        parameters += [_abi_type(context, t) for t in arguments]
        symbol = f"{self._name}.{name}"
        entry = ir.Function(self._module,
                            ir.FunctionType(_abi_type(context, returns), parameters),
                            symbol)
        builder = ir.IRBuilder(entry.append_basic_block("entry"))
        values = list(entry.args[1:] if process else entry.args)
        native = [builder.inttoptr(values[0], context.get_value_type(record))]
        native += [_to_native(context, builder, value, value_type)
                   for value, value_type in zip(values[1:], arguments)]
        state = None
        if problem is not None:
            state = solver_state(builder, values[0], problem.offset)
            native.insert(1, begin_fill(context, builder, problem, state))
        captures = descriptor.argtypes[len(signature.args):]
        native += [context.get_constant(kind, value)
                   for kind, value in zip(captures, constants, strict=True)]
        value = call_method(context, builder, descriptor, native)
        if problem is not None:
            solve(context, builder, problem, state)
        if process:
            builder.ret(ir.Constant(_I64, 0))
        elif returns is types.none:
            builder.ret_void()
        else:
            builder.ret(_to_abi(builder, value, returns))
        self._symbols[name] = symbol

    def finalize(self) -> dict[str, int]:
        """Publish entry addresses only after the entire class has compiled."""
        self.library.add_ir_module(self._module)
        self.library.finalize()
        entries = {}
        for name, symbol in self._symbols.items():
            address = self.library.get_pointer_to_function(symbol)
            if not address:
                raise RuntimeError(f"{name}: missing compiled entry point")
            entries[name] = address
        return entries


__all__ = ["EntryModule"]
