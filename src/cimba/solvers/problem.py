"""A solver method's problem in neutral form, independent of the modeling library."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from typing import TYPE_CHECKING, Any
from collections.abc import Mapping

import numpy as np

from cimba.modeling import SolverMember, SolverProblem

if TYPE_CHECKING:
    from cimba.engine.highs import Problem
    from pyomo.environ import ConcreteModel

MAX_BOX = 1 << 24
# Attributes of the plan itself
RESERVED = frozenset({"status", "objective", "solve"})


class SolverError(ValueError):
    """The optimization model cannot be solved inside a simulation."""


@dataclass(frozen=True)
class Affine:
    """``constant + sum(coefficient * parameter)``, parameters by position."""

    constant: float = 0.0
    terms: tuple[tuple[int, float], ...] = ()

    def __sub__(self, other: Affine) -> Affine:
        terms = dict(self.terms)
        for slot, value in other.terms:
            terms[slot] = terms.get(slot, 0.0) - value
        return Affine(self.constant - other.constant,
                      tuple((s, v) for s, v in terms.items() if v != 0.0))


@dataclass
class Member:
    """Positions of a named parameter or variable, by integer index.

    A parameter's position is its order among the parameters and a variable's
    is its column.
    """

    name: str
    writable: bool
    slots: dict[tuple[int, ...], int]
    dimensions: int

    def box(self, parameters: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lower corner, extent and a dense table of trial values with -1 for holes.

        The columns follow the parameters in ``cpy_solver_state.values``.
        """
        keys = np.array(list(self.slots), dtype=np.int64).reshape(len(self.slots), self.dimensions)
        first = keys.min(axis=0)
        extent = keys.max(axis=0) - first + 1
        size = 1
        for length in extent.tolist():
            size *= length
        if size > MAX_BOX or size < 0:
            raise SolverError(f"{self.name}: its indices span {size} positions; "
                              "number them more densely")
        table = np.full(size, -1, dtype=np.int32)
        positions = (np.ravel_multi_index(tuple((keys - first).T), tuple(extent))
                     if self.dimensions else np.zeros(1, dtype=np.intp))
        offset = 0 if self.writable else parameters
        table[positions] = np.array(list(self.slots.values())) + offset
        return first, extent, table


@dataclass
class Program:
    """What a modeling library supplies: every number is affine in the parameters."""

    parameters: list[float]                  # initial values, nan where unset
    integral: list[bool]                     # one per column
    column_bounds: list[tuple[Affine, Affine]]
    rows: list[tuple[dict[int, Affine], Affine, Affine]]
    costs: dict[int, Affine]
    offset: Affine
    maximize: bool
    members: list[Member]
    unavailable: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class HighsProblem(SolverProblem):
    """A problem prepared for native solution, and the decorator that uses it."""

    members: tuple[SolverMember, ...]
    unavailable: Mapping[str, str]
    native: Problem = field(repr=False)
    #: Trial image after the state header: parameters, then one nan per column
    initial: np.ndarray = field(repr=False)
    description: dict[str, Any]

    def describe(self) -> dict[str, Any]:
        return dict(self.description)


def _native(program: Program, *, mip_gap: float, node_limit: int | None,
            warm_start: bool) -> Problem:
    from cimba.engine.highs import Problem

    count, constant = len(program.integral), len(program.parameters)
    entries = sorted((column, row, value) for row, (body, _, _) in enumerate(program.rows)
                     for column, value in body.items())
    zero = Affine()
    # The row order of the affine map in cpy_solver_program
    numbers = [
        *(program.costs.get(j, zero) for j in range(count)),
        *(lower for lower, _ in program.column_bounds),
        *(upper for _, upper in program.column_bounds),
        *(lower for _, lower, _ in program.rows),
        *(upper for _, _, upper in program.rows),
        *(value for _, _, value in entries),
        program.offset,
    ]
    start, index, values = [0], [], []
    for number in numbers:
        for slot, coefficient in number.terms:
            index.append(slot)
            values.append(coefficient)
        if number.constant != 0.0:
            index.append(constant)
            values.append(number.constant)
        start.append(len(index))
    columns = np.array([column for column, _, _ in entries], dtype=np.int32)
    initial = np.array(program.parameters or [0.0], dtype=np.float64)
    arrays = {
        "initial": initial,
        "map_start": np.array(start, dtype=np.int64),
        "map_index": np.array(index, dtype=np.int32),
        "map_value": np.array(values, dtype=np.float64),
        "column_start": np.searchsorted(columns, np.arange(count + 1)).astype(np.int32),
        "entry_row": np.array([row for _, row, _ in entries], dtype=np.int32),
        "entry_column": columns,
        "integrality": (np.array(program.integral, dtype=np.int32)
                        if any(program.integral) else None),
        "varying": np.array([k for k, (_, _, value) in enumerate(entries) if value.terms],
                            dtype=np.int32),
    }
    return Problem(
        parameters=constant, columns=count, rows=len(program.rows), maximize=program.maximize,
        warm_start=warm_start, mip_gap=mip_gap, node_limit=node_limit, arrays=arrays,
        members=[(m.name, *m.box(constant)) for m in program.members])


def highs(model: ConcreteModel, *, mip_gap: float = 1e-4, node_limit: int | None = None,
          warm_start: bool = True) -> HighsProblem:
    """Decorate the method that fills in a linear or mixed-integer Pyomo model.

    The method receives the problem as ``m``, after ``self``, and sets each
    ``Param`` declared with ``mutable=True`` that it needs. Calling the method
    in compiled code solves the problem and returns a plan with each ``Var``,
    ``status`` and ``objective``. Names and integer indices are those of the
    Pyomo model. Parameters start every call at their Pyomo values.

    The model is converted once, here. Later changes to it have no effect.

    An integer problem counts as solved once its objective is proven to be
    within the relative ``mip_gap`` of the best possible. ``node_limit``
    bounds the search for each solve. There is no time limit because it would
    make results depend on the machine. With ``warm_start`` each solve in a
    trial starts from the previous one. Set it to ``False`` to make a solve
    depend on its parameters alone.
    """
    if isinstance(mip_gap, bool) or not isinstance(mip_gap, Real) or \
            not isfinite(mip_gap) or mip_gap < 0:
        raise SolverError("mip_gap must be a finite nonnegative number")
    if node_limit is not None and (isinstance(node_limit, bool) or
                                   not isinstance(node_limit, Integral) or
                                   not 0 <= node_limit < (1 << 31)):
        raise SolverError("node_limit must be a nonnegative 32-bit integer")
    if not isinstance(warm_start, bool):
        raise SolverError("warm_start must be a boolean")
    try:
        from .pyomo import convert
    except ImportError as exc:
        raise ImportError('For solvers.highs, run pip install "pycimba[highs]"') from exc

    program = convert(model)
    for member in program.members:
        if member.name in RESERVED:
            raise SolverError(f"{member.name}: this name belongs to the plan; "
                              "rename the Pyomo component")
    program.members.sort(key=lambda member: member.name)
    native = _native(program, mip_gap=float(mip_gap),
                     node_limit=None if node_limit is None else int(node_limit),
                     warm_start=warm_start)
    initial = np.array(program.parameters + [np.nan] * len(program.integral), dtype=np.float64)
    initial.flags.writeable = False
    return HighsProblem(
        tuple(SolverMember(m.name, m.dimensions, m.writable) for m in program.members),
        program.unavailable, native, initial,
        {"version": 1, "method": "highs", "name": str(model.name),
         "parameters": len(program.parameters), "variables": len(program.integral),
         "integer_variables": sum(program.integral), "constraints": len(program.rows),
         "mip_gap": float(mip_gap), "node_limit": node_limit, "warm_start": warm_start})
