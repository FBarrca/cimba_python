"""Read a Pyomo model into the neutral program. Requires Pyomo."""

from __future__ import annotations

from math import inf, isnan
from numbers import Integral
from typing import Any

import pyomo.environ as pyo
from pyomo.core.expr.numeric_expr import NPV_MaxExpression, NPV_MinExpression
from pyomo.core.expr.numvalue import native_numeric_types
from pyomo.core.expr.visitor import identify_mutable_parameters, replace_expressions
from pyomo.repn import generate_standard_repn

from cimba.engine.abi import SOLVER_DIMENSIONS
from .problem import Affine, Member, Program, SolverError

# Components that carry no mathematics of their own, or that we translate
_SUPPORTED = {"Var", "Param", "Constraint", "Objective", "Expression", "Block", "Set",
              "RangeSet", "SetOf", "Suffix", "BuildAction", "BuildCheck", "Reference",
              "ConcreteModel"}


def _indices(component, used) -> tuple[list[tuple[int, ...]] | None, str]:
    """Integer index tuples, or None and why compiled code cannot use them."""
    if not component.is_indexed():
        return [()], ""
    keys = []
    for index in used:
        key = index if isinstance(index, tuple) else (index,)
        if not all(isinstance(part, Integral) and not isinstance(part, bool) for part in key):
            return None, (f"index {index!r} is not an integer; number the index set, for "
                          "example with pyo.RangeSet, to use it in compiled code")
        keys.append(tuple(int(part) for part in key))
    if len({len(key) for key in keys}) != 1:
        return None, ("it has no indices" if not keys else "its indices differ in length")
    if len(keys[0]) > SOLVER_DIMENSIONS:
        return None, f"it has more than {SOLVER_DIMENSIONS} index dimensions"
    return keys, ""


def _value(expression, where: str) -> float:
    try:
        value: Any = pyo.value(expression)
        number = float(value)
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise SolverError(f"{where}: {expression} has no numeric value") from exc
    if isnan(number):
        raise SolverError(f"{where}: {expression} is nan")
    return number


class _Coefficients:
    """Express each number of the problem as an affine function of the parameters.

    Replacing a parameter by a stand-in variable lets Pyomo's own linear
    analysis find its coefficient, and reject products of parameters.
    """

    def __init__(self, slots: dict[int, int]):
        self.slots = slots
        self.proxies = pyo.Var(range(len(slots)))
        self.proxies.construct()
        self.substitution = {data: self.proxies[slot] for data, slot in slots.items()}
        self.positions = {id(self.proxies[slot]): slot for slot in slots.values()}

    def __call__(self, expression, where: str) -> Affine:
        if expression.__class__ in native_numeric_types:
            return Affine(_value(expression, where))
        if id(expression) in self.slots:
            return Affine(0.0, ((self.slots[id(expression)], 1.0),))
        involved = [p for p in identify_mutable_parameters(expression) if id(p) in self.slots]
        if not involved:
            return Affine(_value(expression, where))
        names = ", ".join(sorted(p.name for p in involved))
        try:
            linear: Any = generate_standard_repn(
                replace_expressions(expression, self.substitution), quadratic=False)
        except (ValueError, TypeError, ZeroDivisionError) as exc:
            raise SolverError(f"{where}: cannot evaluate {expression}: {exc}") from exc
        if not linear.is_linear():
            raise SolverError(
                f"{where}: {expression} is not linear in the mutable parameters ({names}). "
                "Compute it in the simulation model and pass the result as one parameter")
        return Affine(_value(linear.constant, where), tuple(
            (self.positions[id(variable)], _value(coefficient, where))
            for variable, coefficient in zip(linear.linear_vars, linear.linear_coefs)
            if coefficient != 0))


def _is_concrete(model) -> bool:
    return isinstance(model, pyo.ConcreteModel) and model.is_constructed()


def _strictest(expression, combined) -> list:
    """The bounds in ``max(domain, declared)``, or min for upper bounds."""
    return list(expression.args) if isinstance(expression, combined) else [expression]


def convert(model) -> Program:
    if isinstance(model, pyo.AbstractModel) or not _is_concrete(model):
        raise SolverError("solvers.highs expects a pyomo ConcreteModel; call "
                          "create_instance() on an AbstractModel first")
    for kind in model.collect_ctypes(active=True, descend_into=True):
        if kind.__name__ not in _SUPPORTED:
            raise SolverError(f"{model.name}: {kind.__name__} components are not supported; "
                              "use linear constraints and integer variables")

    parameters: list[float] = []
    slots: dict[int, int] = {}
    members: list[Member] = []
    unavailable: dict[str, str] = {}

    def expose(component, positions: dict, writable: bool) -> None:
        name = component.local_name
        keys, reason = _indices(component, positions)
        if keys is None:
            unavailable[name] = reason
        else:
            members.append(Member(name, writable, dict(zip(keys, positions.values())), len(keys[0])))

    # Parameters inside sub-blocks keep their values. Only the model's own
    # components have a name that model code can write.
    for parameter in model.component_objects(pyo.Param, descend_into=False):
        if not parameter.mutable:
            unavailable[parameter.local_name] = "declare it with mutable=True to set it"
            continue
        positions = {}
        for index in parameter.index_set():
            data = parameter[index]
            positions[index] = len(parameters)
            slots[id(data)] = len(parameters)
            try:
                parameters.append(float(data.value))
            except (ValueError, TypeError):
                parameters.append(float("nan"))     # must be set before solve()
        expose(parameter, positions, True)
    affine = _Coefficients(slots)

    columns: dict[int, int] = {}
    integral: list[bool] = []
    column_bounds: list[tuple[Affine, Affine]] = []
    rows: list[tuple[dict[int, Affine], Affine, Affine]] = []
    unlimited = Affine(-inf), Affine(inf)
    for variable in model.component_objects(pyo.Var, active=True, descend_into=True):
        positions = {}
        for index, data in variable.items():
            if id(data) in columns:      # a pyo.Reference to another variable
                positions[index] = columns[id(data)]
                continue
            positions[index] = len(columns)
            columns[id(data)] = len(columns)
            integer = data.is_integer() or data.is_binary()
            if not integer and not data.is_continuous():
                raise SolverError(f"{data.name}: domain {data.domain} is not supported")
            integral.append(integer)
            if data.fixed:
                fixed = Affine(_value(data, data.name))
                column_bounds.append((fixed, fixed))
                continue
            limits = []
            for bound, combined, side in ((data.lower, NPV_MaxExpression, "lower"),
                                          (data.upper, NPV_MinExpression, "upper")):
                if bound is None:
                    limits.append(unlimited[side == "upper"])
                    continue
                # A column has one bound. Any other becomes a constraint, since
                # which one is stricter can change with the parameters.
                first, *others = (affine(part, f"{data.name} {side} bound")
                                  for part in _strictest(bound, combined))
                limits.append(first)
                for other in others:
                    rows.append(({columns[id(data)]: Affine(1.0)},
                                 *((other, unlimited[1]) if side == "lower"
                                   else (unlimited[0], other))))
            column_bounds.append((limits[0], limits[1]))
        if variable.parent_block() is model:
            expose(variable, positions, False)
    if not columns:
        raise SolverError(f"{model.name}: the model has no variables")

    def linear(expression, where: str) -> tuple[dict[int, Affine], Affine]:
        form: Any = generate_standard_repn(expression, compute_values=False, quadratic=False)
        if not form.is_linear():
            raise SolverError(f"{where}: {form.nonlinear_expr} is not linear in the variables")
        body = {}
        for variable, coefficient in zip(form.linear_vars, form.linear_coefs):
            if id(variable) not in columns:
                raise SolverError(f"{where}: {variable.name} is not a variable of this model")
            value = affine(coefficient, where)
            if value.terms or value.constant != 0.0:
                body[columns[id(variable)]] = value
        return body, affine(form.constant, where)

    for constraint in model.component_data_objects(pyo.Constraint, active=True,
                                                   descend_into=True):
        where = constraint.name
        body, constant = linear(constraint.body, where)
        lower, upper = constraint.lower, constraint.upper
        rows.append((body,
                     Affine(-inf) if lower is None else affine(lower, where) - constant,
                     Affine(inf) if upper is None else affine(upper, where) - constant))

    objectives = list(model.component_data_objects(pyo.Objective, active=True,
                                                   descend_into=True))
    if len(objectives) != 1:
        raise SolverError(f"{model.name}: expected one active objective, found {len(objectives)}")
    objective, = objectives
    costs, offset = linear(objective.expr, objective.name)
    return Program(parameters, integral, column_bounds, rows, costs, offset,
                   objective.sense == pyo.maximize, members, unavailable)
