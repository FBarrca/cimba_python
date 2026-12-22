"""Reuse inherited callbacks whose compiled view of the receiver is identical."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from struct import pack

from cimba.layout import RecordLayout
from .numba_compat import ClassLibrary, receiver_attributes


class Compilation:
    """Compilation accounting and reusable entries for one run's class set.

    The entry ABI passes the record address. Reads and writes depend on field
    offsets and types, and virtual calls load the concrete record's own table.
    A common implementation is valid only when every access agrees. An array
    view or a plan embeds the concrete class name for errors, so keep it local.
    """

    def __init__(self):
        self.misses = 0
        self._attributes: dict[object, dict[str, bool] | None] = {}
        self.entries: dict[tuple, tuple[int, ClassLibrary]] = {}

    @contextmanager
    def active(self):
        """Include classes reached recursively during spawn lowering."""
        token = current_compilation.set(self)
        try:
            yield
        finally:
            current_compilation.reset(token)

    def key(self, layout: RecordLayout, method, signature, process: bool) -> tuple | None:
        if method not in self._attributes:
            self._attributes[method] = receiver_attributes(method)
        attributes = self._attributes[method]
        if attributes is None:
            return None

        schema = layout.schema
        bindings = []
        for name, called in attributes.items():
            field = schema.fields_by_name.get(name)
            if field is not None:
                if field.kind == "array":
                    return None
                bindings.append((name, field.kind, field.value_type, field.optional,
                                 layout.offset(name)))
            elif name in schema.signatures_by_name and called:
                # The caller supplies omitted arguments. An override may change
                # their values, including the sign of a floating-point zero.
                sig = schema.signature(name)
                if sig.solver is not None:
                    return None
                defaults = tuple(pack("d", d) if isinstance(d, float) else d
                                 for d in sig.defaults)
                bindings.append((name, "function", schema.slot_indices[name],
                                 sig.types, sig.returns, defaults))
            elif name in schema.events + schema.predicates:
                role = "event" if name in schema.events else "predicate"
                bindings.append((name, role, schema.slot_indices[name]))
            else:
                return None
        return method, process, signature.args[1:], signature.return_type, tuple(bindings)


# A compilation can span multiple structural variants. Keep it out of the
# class cache key so the global cache retains no experiment-specific state.
current_compilation: ContextVar[Compilation | None] = ContextVar("compilation", default=None)
