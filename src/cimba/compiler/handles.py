"""Registration of Numba overloads used inside compiled model code."""

from __future__ import annotations

import numpy as np
from numba import types

from cimba.engine.abi import POINTER
from cimba.layout import HANDLE_ENTITIES, HANDLE_TITLE, STORE_MODEL_TARGETS
from .numba_compat import infer_getattr, intrinsic, make_overload_method_template, overload

_HANDLE_SIZE = np.dtype(POINTER).itemsize


def handle_field(record) -> str | None:
    """An entity is one pointer. A model may use any of the same field names.

    Numba exposes the dtype title as a second key for the same pointer.
    Model-valued stores use their target marker instead of the common title.
    """
    if not isinstance(record, types.Record) or record.size != _HANDLE_SIZE:
        return None
    for name, member in record.fields.items():
        if (name in HANDLE_ENTITIES and member.type == types.uintp and
                (member.title == HANDLE_TITLE or member.title in STORE_MODEL_TARGETS)):
            return name
    return None


@intrinsic
def record_address(typing_context, value):
    if not isinstance(value, types.Record):
        raise TypeError("expected a model or handle record")

    def codegen(context, builder, signature, arguments):
        return builder.ptrtoint(arguments[0], context.get_value_type(types.intp))

    return types.intp(value), codegen


def record_method(name, predicate, prefer_literal=False):
    """Register a method only on its handle record kind.

    Numba's ordinary ``overload_method(types.Record, ...)`` claims the method
    name on *every* record, including unrelated model fields with that name.
    Restricting attribute resolution here keeps handle methods transparent to
    ordinary record attributes. ``prefer_literal`` types literal arguments as
    literals, for arguments resolved at compile time.
    """
    def decorate(function):
        base = make_overload_method_template(
            types.Record, name, function, inline="never",
            prefer_literal=prefer_literal)

        class HandleMethod(base):
            def _resolve(self, record, attr):  # pyright: ignore[reportIncompatibleMethodOverride]
                if attr != name or not predicate(record):
                    return None
                return super()._resolve(record, attr)

        infer_getattr(HandleMethod)
        overload(function, prefer_literal=prefer_literal)(function)
        return function
    return decorate
