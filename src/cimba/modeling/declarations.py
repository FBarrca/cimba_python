"""Resolve inherited annotations once for both assignment and model inspection."""

from __future__ import annotations

from functools import lru_cache
from types import MappingProxyType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints


def _declaration(annotation: Any) -> tuple[Any, bool]:
    if get_origin(annotation) in (UnionType, Union):
        members = get_args(annotation)
        if len(members) == 2 and type(None) in members:
            return next(t for t in members if t is not type(None)), True
    return annotation, False


@lru_cache(maxsize=512)
def declarations(cls: type) -> MappingProxyType[str, tuple[Any, bool]]:
    """Only complete resolutions enter the cache. Forward names may appear later."""
    hints = get_type_hints(cls, include_extras=True)
    return MappingProxyType({name: _declaration(hint) for name, hint in hints.items()})


def assignment(cls: type, name: str) -> tuple[Any, bool]:
    try:
        return declarations(cls).get(name, (None, False))
    except (NameError, AttributeError):
        # A class may still be under construction. Check declarations we can
        # see now and let strict schema resolution report any remaining errors.
        for base in cls.__mro__:
            if name in vars(base).get("__annotations__", {}):
                try:
                    return declarations(base)[name]
                except (NameError, AttributeError):
                    return _declaration(base.__annotations__[name])
        return None, False
