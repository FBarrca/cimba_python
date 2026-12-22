"""Compile one model class to native entry points without inspecting its instances."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
import inspect
from types import MappingProxyType

import numpy as np

from numba import from_dtype, types

from cimba.layout import RecordLayout
from cimba.engine.abi import HOOK_DESCRIPTOR, INPUT_DESCRIPTOR, PROCESS_DESCRIPTOR
from cimba.modeling import implementation
from cimba.schema import INPUT_KINDS, ClassSchema
from .entries import EntryModule
from .inheritance import Compilation, current_compilation
from .numba_compat import ClassLibrary, global_compiler_lock
from .views import register_reachable_views
from .functions import function_signature


class ModelCompileError(RuntimeError):
    pass


@dataclass(frozen=True)
class CompiledClass:
    schema: ClassSchema
    layout: RecordLayout
    entries: Mapping[str, int]
    dispatch: np.ndarray
    dynamic_processes: np.ndarray
    dynamic_starts: np.ndarray
    dynamic_ends: np.ndarray
    dynamic_inputs: np.ndarray
    libraries: tuple[ClassLibrary, ...]


def _signatures(schema: ClassSchema, record_type):
    """Yield ``(name, nopython signature, is_process)`` for every method."""
    for name in schema.events:
        yield name, types.void(record_type), False
    for name in schema.predicates:
        yield name, types.boolean(record_type), False
    for name in schema.functions:
        yield name, function_signature(schema, name, record_type), False
    for name, _, _ in schema.processes:
        yield name, types.void(record_type), True
    for name in schema.starts + schema.ends:
        yield name, types.void(record_type), False


def _entries(layout: RecordLayout, shared: Compilation | None):
    schema = layout.schema
    record_type = from_dtype(layout.dtype)
    entries: dict[str, int] = {}
    libraries: set[ClassLibrary] = set()
    pending: dict[str, tuple] = {}
    native = None
    for name, signature, is_process in _signatures(schema, record_type):
        method = implementation(getattr(schema.cls, name))
        try:
            if shared is not None and name not in vars(schema.cls):
                key = shared.key(layout, method, signature, is_process)
                if key is not None:
                    if key in shared.entries:
                        entries[name], owner = shared.entries[key]
                        libraries.add(owner)
                        continue
                    pending[name] = key
            if native is None:
                native = EntryModule(schema)
            native.add(name, method, signature, process=is_process)
        except Exception as exc:
            raise _compile_error(schema.cls, method, exc) from exc
    if native is not None:
        entries.update(native.finalize())
        libraries.add(native.library)
        if shared is not None:
            for name, key in pending.items():
                shared.entries[key] = entries[name], native.library
    return MappingProxyType(entries), tuple(libraries)


def ensure(schema: ClassSchema) -> CompiledClass:
    # Lock around the cache lookup as well as publication. Two independent
    # preparations of a new class must never emit it twice.
    with global_compiler_lock:
        return _compile(schema)


def cache_info():
    return _compile.cache_info()


def clear_cache() -> None:
    with global_compiler_lock:
        _compile.cache_clear()


@lru_cache(maxsize=None)
def _compile(schema: ClassSchema) -> CompiledClass:
    """Build and retain a class's native code and immutable dispatch tables."""
    compilation = current_compilation.get()
    if compilation is not None:
        compilation.misses += 1
    layout = RecordLayout.of(schema)
    register_reachable_views(schema)
    entries, libraries = _entries(layout, compilation)
    dispatch = np.zeros(max(1, len(schema.slots)), dtype=np.uintp)
    for index, name in enumerate(schema.slots):
        dispatch[index] = entries[name]
    dynamic_processes = np.array([
        (0, entries[name], priority, copies, name.encode("utf-8")[:31])
        for name, copies, priority in schema.processes], dtype=PROCESS_DESCRIPTOR)
    dynamic_starts = np.array(
        [(0, entries[name]) for name in schema.starts], dtype=HOOK_DESCRIPTOR)
    dynamic_ends = np.array(
        [(0, entries[name]) for name in schema.ends], dtype=HOOK_DESCRIPTOR)
    dynamic_inputs = np.array(
        [(0, layout.offset(field.name),
          f"{schema.cls.__name__}.{field.name}".encode("utf-8")[:95])
         for field in schema.fields if field.kind in INPUT_KINDS],
        dtype=INPUT_DESCRIPTOR)
    for table in (dispatch, dynamic_processes, dynamic_starts, dynamic_ends,
                  dynamic_inputs):
        table.flags.writeable = False
    return CompiledClass(schema, layout, entries, dispatch, dynamic_processes,
                         dynamic_starts, dynamic_ends, dynamic_inputs, libraries)


def _compile_error(cls, method, original: Exception) -> ModelCompileError:
    filename = inspect.getsourcefile(method) or "<unknown>"
    try:
        line = inspect.getsourcelines(method)[1]
    except (OSError, TypeError):
        line = 0
    return ModelCompileError(
        f"{filename}:{line}: {cls.__name__}.{method.__name__}: {original}")
