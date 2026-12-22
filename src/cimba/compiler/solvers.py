"""``cb.Solver`` fields in compiled model code.

Names resolve against the problem in the class default, so a misspelled
parameter is a compile error. Shapes belong to each configured problem: the
native call checks indices against them and fails the trial when one is
outside the Pyomo index set.
"""

from __future__ import annotations

import operator

from typing import Any

from llvmlite import ir
from numba import types

from cimba.engine.abi import SOLVER_STATE
from cimba.modeling import Solver, SolverMember, SolveStatus
from .enums import member_type
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, NumbaTypeError, cgutils, infer_getattr, infer_global, lower_builtin, lower_cast,
    lower_getattr_generic, lower_setattr_generic, models, native_function, register_model,
    signature,
)

_I64 = ir.IntType(64)
_POINTER = ir.IntType(8).as_pointer()
_INDEX = (types.Integer, types.IntEnumMember)
_STATUS = member_type(SolveStatus)


class SolverViewType(types.Type):
    """The solver field ``label``. The value is the address of its record slot."""

    def __init__(self, label: str, solver: Solver):
        self.label = label
        self.members = {m.name: (i, m) for i, m in enumerate(solver.members)}
        self.unavailable = solver.unavailable
        super().__init__(name=f"SolverView[{label}, {solver.members}]")

    def member(self, name: str) -> tuple[int, SolverMember]:
        if name in self.members:
            return self.members[name]
        if name in self.unavailable:
            raise TypeError(f"{self.label}.{name} cannot be used in compiled code: "
                            f"{self.unavailable[name]}")
        names = ", ".join(self.members)
        raise TypeError(f"{self.label}: the Pyomo model has no parameter or variable "
                        f"{name!r} (it has {names})")


class SolverMemberType(types.Type):
    """An indexed parameter or variable, before indexing."""

    def __init__(self, solver: SolverViewType, name: str):
        self.solver = solver
        self.position, self.member = solver.member(name)
        self.label = f"{solver.label}.{name}"
        super().__init__(name=f"SolverMember[{solver.name}, {name}]")


register_model(SolverViewType)(models.OpaqueModel)
register_model(SolverMemberType)(models.OpaqueModel)


def _state(builder, slot):
    return builder.load(builder.bitcast(slot, _POINTER.as_pointer()))


def _label(context, builder, view: SolverViewType):
    return context.insert_const_string(builder.module, view.label)


def _location(context, builder, view: SolverViewType, slot, position: int, indices):
    """Address of one value. The native call fails the trial for a bad index."""
    if indices:
        array = cgutils.alloca_once(builder, _I64, size=len(indices))
        for i, index in enumerate(indices):
            builder.store(index, builder.gep(array, [ir.Constant(_I64, i)]))
        pointer = builder.bitcast(array, _POINTER)
    else:
        pointer = ir.Constant(_POINTER, None)
    address = builder.call(native_function(builder, "cpy_solver_at"), [
        _state(builder, slot), ir.Constant(_I64, position), pointer,
        _label(context, builder, view)])
    return builder.bitcast(address, ir.DoubleType().as_pointer())


def _check_write(label: str, member: SolverMember, value) -> None:
    if not member.writable:
        raise NumbaTypeError(f"{label} is a variable: solve() chooses its value. "
                             "Model code can set mutable parameters")
    if not isinstance(value, (types.Integer, types.Float, types.Boolean, types.IntEnumMember)):
        raise NumbaTypeError(f"{label} holds numbers, got {value}")


class _Solve(AbstractTemplate):
    key = Solver.solve

    def generic(self, args, kws):
        if args or kws:
            raise TypeError("Solver.solve() takes no arguments; set the parameters first")
        receiver: Any = self
        return signature(_STATUS, recvr=receiver.this)


@infer_getattr
class SolverAttributes(AttributeTemplate):
    key = SolverViewType

    def generic_resolve(self, view, attr):
        if attr == "solve":
            return types.BoundFunction(_Solve, view)
        if attr == "objective":
            return types.float64
        _, member = view.member(attr)
        return SolverMemberType(view, attr) if member.dimensions else types.float64


@lower_builtin(Solver.solve, SolverViewType)
def solve(context, builder, sig, args):
    return builder.call(native_function(builder, "cpy_solver_solve"),
                        [_state(builder, args[0]), _label(context, builder, sig.args[0])])


@lower_getattr_generic(SolverViewType)
def get_attribute(context, builder, view, value, attr):
    if attr == "objective":
        fields = SOLVER_STATE.fields
        assert fields is not None
        offset = fields["objective"][1]  # pyright: ignore[reportArgumentType]
        address = builder.gep(_state(builder, value), [ir.Constant(_I64, offset)])
        return builder.load(builder.bitcast(address, ir.DoubleType().as_pointer()))
    position, member = view.member(attr)
    if member.dimensions:
        return value        # The member type carries the rest.
    return builder.load(_location(context, builder, view, value, position, ()))


def _indexed(member: SolverMemberType) -> NumbaTypeError:
    return NumbaTypeError(f"{member.label} is indexed: assign its elements "
                          f"({member.member.name}[i] = value)")


@lower_cast(types.Any, SolverMemberType)
def assign_whole_member(context, builder, fromty, toty, val):
    """Numba casts an assigned value to the attribute's type before the setter."""
    raise _indexed(toty)


@lower_setattr_generic(SolverViewType)
def set_attribute(context, builder, sig, args, attr):
    view, value = sig.args
    if attr in ("objective", "solve"):
        raise NumbaTypeError(f"{view.label}.{attr} is read-only")
    position, member = view.member(attr)
    if member.dimensions:
        raise _indexed(value)
    _check_write(f"{view.label}.{attr}", member, value)
    stored = context.cast(builder, args[1], value, types.float64)
    builder.store(stored, _location(context, builder, view, args[0], position, ()))
    return context.get_dummy_value()


def _index_types(index: Any) -> tuple[types.Type, ...]:
    if isinstance(index, types.BaseTuple):
        parts: Any = index
        return tuple(parts)
    return (index,)


def _check_index(member: SolverMemberType, index) -> None:
    parts = _index_types(index)
    if not all(isinstance(part, _INDEX) for part in parts):
        raise TypeError(f"{member.label}: index with integers, got {index}")
    if len(parts) != member.member.dimensions:
        raise TypeError(f"{member.label} takes {member.member.dimensions} "
                        f"ind{'ex' if member.member.dimensions == 1 else 'ices'}, "
                        f"got {len(parts)}")


def _element(context, builder, member: SolverMemberType, slot, index, index_type):
    values = (cgutils.unpack_tuple(builder, index)
              if isinstance(index_type, types.BaseTuple) else [index])
    indices = [context.cast(builder, value, kind, types.int64)
               for value, kind in zip(values, _index_types(index_type))]
    return _location(context, builder, member.solver, slot, member.position, indices)


@infer_global(operator.getitem)
class MemberGet(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 2 and isinstance(args[0], SolverMemberType):
            _check_index(*args)
            return types.float64(*args)


@lower_builtin(operator.getitem, SolverMemberType, types.Any)
def member_get(context, builder, sig, args):
    return builder.load(_element(context, builder, sig.args[0], args[0], args[1], sig.args[1]))


@infer_global(operator.setitem)
class MemberSet(AbstractTemplate):
    def generic(self, args, kws):
        if len(args) == 3 and isinstance(args[0], SolverMemberType):
            member, index, value = args
            _check_index(member, index)
            _check_write(member.label, member.member, value)
            return types.none(member, index, value)


@lower_builtin(operator.setitem, SolverMemberType, types.Any, types.Any)
def member_set(context, builder, sig, args):
    member, index, value = sig.args
    stored = context.cast(builder, args[2], value, types.float64)
    builder.store(stored, _element(context, builder, member, args[0], args[1], index))
    return context.get_dummy_value()


__all__ = ["SolverViewType"]
