"""Solver methods (``@cb.solvers.highs``) in compiled model code.

A call runs in the method's entry point: ``cpy_solver_begin`` resets the
parameters, the method's own code fills them in, and ``cpy_solver_solve``
solves the problem. The caller then reads the values through a plan.

Both views address the same trial state. The method sees parameters only and
the caller cannot write. Names resolve against the problem that decorates the
method, so a misspelled one is a compile error. Shapes can differ in a
subclass: the native call checks indices against the actual problem.
"""

from __future__ import annotations

import operator
from typing import Any

from llvmlite import ir
from numba import types

from cimba.engine.abi import SOLVER_STATE
from cimba.modeling import SolverMember, SolverProblem, SolveStatus
from .enums import member_type
from .numba_compat import (
    AbstractTemplate, AttributeTemplate, NumbaTypeError, cgutils, infer_getattr,
    infer_global, lower_builtin, lower_cast, lower_getattr_generic, lower_setattr_generic,
    models, native_function, register_model, signature,
)

_I64 = ir.IntType(64)
_POINTER = ir.IntType(8).as_pointer()
_INDEX = (types.Integer, types.IntEnumMember)
_RESULTS = {"status": member_type(SolveStatus), "objective": types.float64}


class _ProblemView(types.Type):
    """The problem of solver method ``label``, seen from one side of the call.

    Numba shares one instance among types of the same name. Two classes can have
    the same name too, for example after a notebook cell runs again, so the
    type's name must hold everything that compiled code or an error uses.
    """

    def __init__(self, kind: str, label: str, problem: SolverProblem):
        self.label = label
        self.members = {m.name: (i, m) for i, m in enumerate(problem.members)}
        self.unavailable = problem.unavailable
        super().__init__(name=f"{kind}[{label}, {problem.members}, "
                              f"{sorted(problem.unavailable.items())}]")

    def member(self, name: str) -> tuple[int, SolverMember]:
        if name in self.members:
            return self.members[name]
        if name in self.unavailable:
            raise NumbaTypeError(f"{self.label}: {name} cannot be used in compiled code: "
                                 f"{self.unavailable[name]}")
        raise NumbaTypeError(f"{self.label}: the Pyomo model has no parameter or variable "
                             f"{name!r} (it has {', '.join(self.members)})")


class SolverFillType(_ProblemView):
    """The method's second parameter. ``offset`` locates the state in its record."""

    def __init__(self, label: str, problem: SolverProblem, offset: int):
        self.offset = offset
        super().__init__(f"SolverFill@{offset}", label, problem)

    def member(self, name: str) -> tuple[int, SolverMember]:
        if name == "solve":
            raise NumbaTypeError(f"{self.label}: the problem is solved when the method ends")
        if name in _RESULTS:
            raise NumbaTypeError(f"{self.label}: read {name} from the plan that the call returns")
        position, member = super().member(name)
        if not member.writable:
            raise NumbaTypeError(f"{self.label}: {name} is a variable, which the solver "
                                 "chooses. Read it from the plan that the call returns")
        return position, member


class PlanType(_ProblemView):
    """The solved problem, as returned to the caller."""

    def __init__(self, label: str, problem: SolverProblem):
        super().__init__("Plan", label, problem)


class SolverMemberType(types.Type):
    """An indexed parameter or variable, before indexing."""

    def __init__(self, view: _ProblemView, name: str):
        self.view = view
        self.position, self.member = view.member(name)
        super().__init__(name=f"SolverMember[{view.name}, {name}]")


@register_model(SolverFillType)
@register_model(PlanType)
@register_model(SolverMemberType)
class ProblemViewModel(models.StructModel):
    """``serial`` identifies the call that made a plan, or is 0 while filling in."""

    def __init__(self, dmm, fe_type):
        super().__init__(dmm, fe_type, [("state", types.voidptr), ("serial", types.uint64)])


# ------------------------------------------------------------------ the call
def solver_state(builder, record_address, offset: int):
    """Load the state pointer stored at ``offset`` in the model record."""
    address = builder.add(record_address, ir.Constant(_I64, offset))
    return builder.load(builder.inttoptr(address, _POINTER.as_pointer()))


def _state_field(builder, state, name: str, value_type: ir.Type):
    fields = SOLVER_STATE.fields
    assert fields is not None
    layout: Any = fields[name]
    address = builder.gep(state, [ir.Constant(_I64, layout[1])])
    return builder.load(builder.bitcast(address, value_type.as_pointer()))


def _label(context, builder, view: _ProblemView):
    return context.insert_const_string(builder.module, view.label)


def _view(context, builder, view: _ProblemView, state, serial):
    value = cgutils.create_struct_proxy(view)(context, builder)
    value.state, value.serial = state, serial
    return value._getvalue()


def begin_fill(context, builder, view: SolverFillType, state):
    builder.call(native_function(builder, "cpy_solver_begin"),
                 [state, _label(context, builder, view)])
    return _view(context, builder, view, state, ir.Constant(_I64, 0))


def solve(context, builder, view: SolverFillType, state) -> None:
    builder.call(native_function(builder, "cpy_solver_solve"),
                 [state, _label(context, builder, view)])


def current_plan(context, builder, plan: PlanType, record, offset: int):
    state = solver_state(builder, builder.ptrtoint(record, _I64), offset)
    return _view(context, builder, plan, state, _state_field(builder, state, "serial", _I64))


# ------------------------------------------------------------------ names
def _location(context, builder, view: _ProblemView, value, position: int, indices):
    """Address of one number. The native call fails the trial for a bad index."""
    if indices:
        array = cgutils.alloca_once(builder, _I64, size=len(indices))
        for i, index in enumerate(indices):
            builder.store(index, builder.gep(array, [ir.Constant(_I64, i)]))
        pointer = builder.bitcast(array, _POINTER)
    else:
        pointer = ir.Constant(_POINTER, None)
    address = builder.call(native_function(builder, "cpy_solver_at"), [
        value.state, ir.Constant(_I64, position), pointer, value.serial,
        _label(context, builder, view)])
    return builder.bitcast(address, ir.DoubleType().as_pointer())


@infer_getattr
class ProblemAttributes(AttributeTemplate):
    key = _ProblemView

    def generic_resolve(self, view, attr):
        if isinstance(view, PlanType) and attr in _RESULTS:
            return _RESULTS[attr]
        _, member = view.member(attr)
        return SolverMemberType(view, attr) if member.dimensions else types.float64


@lower_getattr_generic(_ProblemView)
def get_attribute(context, builder, view, value, attr):
    parts = cgutils.create_struct_proxy(view)(context, builder, value=value)
    call = [parts.state, parts.serial, _label(context, builder, view)]
    if attr == "objective":
        return builder.call(native_function(builder, "cpy_solver_objective"), call)
    if attr == "status":
        builder.call(native_function(builder, "cpy_solver_check"), call)
        return _state_field(builder, parts.state, "status", _I64)
    position, member = view.member(attr)
    if member.dimensions:
        return value        # The member type carries the rest.
    return builder.load(_location(context, builder, view, parts, position, ()))


def _check_write(view: _ProblemView, value) -> None:
    if isinstance(view, PlanType):
        raise NumbaTypeError(f"{view.label}: a plan is read-only. Set parameters in the method")
    if not isinstance(value, (types.Integer, types.Float, types.Boolean, types.IntEnumMember)):
        raise NumbaTypeError(f"{view.label}: parameters hold numbers, got {value}")


def _indexed(member: SolverMemberType) -> NumbaTypeError:
    name = member.member.name
    return NumbaTypeError(f"{member.view.label}: {name} is indexed: assign its elements "
                          f"({name}[i] = value)")


@lower_cast(types.Any, SolverMemberType)
def assign_whole_member(context, builder, fromty, toty, val):
    """Numba casts an assigned value to the attribute's type before the setter."""
    raise _indexed(toty)


@lower_setattr_generic(_ProblemView)
def set_attribute(context, builder, sig, args, attr):
    view, value = sig.args
    _check_write(view, value)
    if isinstance(value, SolverMemberType):
        raise _indexed(value)
    position, _ = view.member(attr)
    parts = cgutils.create_struct_proxy(view)(context, builder, value=args[0])
    stored = context.cast(builder, args[1], value, types.float64)
    builder.store(stored, _location(context, builder, view, parts, position, ()))
    return context.get_dummy_value()


# ------------------------------------------------------------------ elements
def _index_types(index: Any) -> tuple[types.Type, ...]:
    if isinstance(index, types.BaseTuple):
        parts: Any = index
        return tuple(parts)
    return (index,)


def _check_index(member: SolverMemberType, index) -> None:
    where, wanted = f"{member.view.label}: {member.member.name}", member.member.dimensions
    parts = _index_types(index)
    if not all(isinstance(part, _INDEX) for part in parts):
        raise NumbaTypeError(f"{where}: index with integers, got {index}")
    if len(parts) != wanted:
        raise NumbaTypeError(f"{where} takes {wanted} ind{'ex' if wanted == 1 else 'ices'}, "
                             f"got {len(parts)}")


def _element(context, builder, member: SolverMemberType, value, index, index_type):
    values = (cgutils.unpack_tuple(builder, index)
              if isinstance(index_type, types.BaseTuple) else [index])
    indices = [context.cast(builder, part, kind, types.int64)
               for part, kind in zip(values, _index_types(index_type))]
    parts = cgutils.create_struct_proxy(member)(context, builder, value=value)
    return _location(context, builder, member.view, parts, member.position, indices)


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
            _check_write(member.view, value)
            return signature(types.none, member, index, value)


@lower_builtin(operator.setitem, SolverMemberType, types.Any, types.Any)
def member_set(context, builder, sig, args):
    member, index, value = sig.args
    stored = context.cast(builder, args[2], value, types.float64)
    builder.store(stored, _element(context, builder, member, args[0], args[1], index))
    return context.get_dummy_value()


__all__ = ["PlanType", "SolverFillType", "begin_fill", "current_plan", "solve", "solver_state"]
