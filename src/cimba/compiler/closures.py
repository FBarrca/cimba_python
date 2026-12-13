"""Share nopython bodies among callbacks built by the same Python factory.

Each entry still has its own symbol and supplies its own scalar constants.
Only lift a captured value if every use is a conversion to a known scalar
type or an index into a checked PyCimba view. In particular, literal-dependent
overloads, Python tuple indexing and control flow retain full specialization.
"""

from __future__ import annotations

from collections import Counter
from types import FunctionType
from typing import Any

from numba import types

from cimba.schema import ClassSchema
from .calls import scalar_functions
from .numba_compat import ConstantInferenceError, frontend, numba_ir as ir, parameterize


def _receiver_field(body, variable):
    """Resolve a direct attribute of the receiver, without following a branch."""
    try:
        field = body.get_definition(variable)
        if isinstance(field, ir.Expr) and field.op == "getattr":
            base = body.get_definition(field.value)
            if isinstance(base, ir.Arg) and base.index == 0:
                return field.attr
    except KeyError:
        pass  # Multiple definitions cannot prove a particular receiver.
    return None


def _scalar_use(body, statement, name, fields):
    if isinstance(statement, ir.SetItem):
        return (statement.index.name == name and statement.value.name != name
                and fields.get(_receiver_field(body, statement.target)) == "array")
    if not isinstance(statement, ir.Assign) or not isinstance(statement.value, ir.Expr):
        return False
    expr = statement.value
    if expr.op == "getitem":
        return (expr.index.name == name and
                fields.get(_receiver_field(body, expr.value)) in {"array", "collection"})
    if expr.op == "call" and expr.vararg is None and expr.varkwarg is None:
        try:
            target = body.infer_constant(expr.func.name)
        except ConstantInferenceError:
            return False
        return isinstance(target, FunctionType) and target in scalar_functions
    return False


def _shared_body(method, fields, count):
    body = frontend(method)
    statements = [stmt for block in body.blocks.values() for stmt in block.body]
    loads = []
    indices = set()
    for stmt in statements:
        if isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.FreeVar):
            loads.append(stmt)
            indices.add(stmt.value.index)
    if indices != set(range(count)):
        return None
    captured = {load.target.name for load in loads}
    for stmt in statements:
        if isinstance(stmt, ir.Assign) and isinstance(stmt.value, ir.FreeVar):
            continue
        for variable in stmt.list_vars():
            if variable.name in captured and not _scalar_use(body, stmt, variable.name, fields):
                return None
    return parameterize(body, loads, count)


def _arguments(method):
    """Only these Python scalars have a fixed, lossless machine representation."""
    try:
        values = tuple(cell.cell_contents for cell in method.__closure__)
    except ValueError:  # Let Numba diagnose an unbound closure cell.
        return None
    kinds = []
    for value in values:
        if type(value) is float:
            kinds.append(types.float64)
        elif type(value) is int and -(1 << 63) <= value < (1 << 63):
            kinds.append(types.int64)
        else:
            return None
    return values, tuple(kinds)


class CallbackBodies:
    """One temporary cache per class. It never retains another class's code."""

    def __init__(self, schema: ClassSchema):
        counts = Counter(id(method.__code__) for method in vars(schema.cls).values()
                         if isinstance(method, FunctionType) and method.__closure__)
        self._repeated = {key for key, count in counts.items() if count > 1}
        self._fields = {field.name: field.kind for field in schema.fields} if self._repeated else {}
        self._bodies: dict[tuple, Any] = {}

    def lower(self, library, context, method, signature):
        captures = None
        if isinstance(method, FunctionType) and id(method.__code__) in self._repeated:
            captures = _arguments(method)
        if captures is None:
            return library.lower(context, method, signature), ()

        values, kinds = captures
        key = id(method.__code__), id(method.__globals__), signature, kinds
        if key not in self._bodies:
            body = _shared_body(method, self._fields, len(values))
            descriptor = None
            if body is not None:
                extended = signature.replace(args=signature.args + kinds)
                descriptor = library.lower(context, method, extended, body=body)
            self._bodies[key] = descriptor
        if self._bodies[key] is None:
            return library.lower(context, method, signature), ()
        return self._bodies[key], values
