"""Load the native library and expose its host ABI through ctypes."""

from __future__ import annotations

import ctypes
from functools import lru_cache
from importlib import resources

from .abi import ABI_VERSION, INPUT_SLOT, TRIAL_HEADER
from .signatures import PROBES, SIGNATURES


def _bind(library, name: str) -> None:
    result, *arguments = SIGNATURES[name]
    try:
        symbol = getattr(library, name)
    except AttributeError as exc:
        raise ImportError(f"PyCimba native runtime missing required symbol {name}") from exc
    symbol.argtypes = tuple(arguments)
    symbol.restype = result


@lru_cache(maxsize=1)
def load():
    directory = resources.files("cimba")
    candidates = ("libcimba_py.so", "libcimba_py.dylib", "cimba_py.dll")
    path = next((directory / name for name in candidates
                 if (directory / name).is_file()), None)
    if path is None:
        raise ImportError(f"standalone PyCimba runtime missing from {directory}")
    library = ctypes.CDLL(str(path))
    for name in PROBES:
        _bind(library, name)
    if library.cpy_abi_version() != ABI_VERSION:
        raise ImportError("PyCimba native ABI version mismatch")
    if library.cpy_input_slot_sizeof() != INPUT_SLOT.itemsize:
        raise ImportError("PyCimba InputSlot size mismatch")
    if library.cpy_trial_header_sizeof() != TRIAL_HEADER.itemsize:
        raise ImportError("PyCimba TrialHeader size mismatch")
    for name in SIGNATURES:
        if name not in PROBES:
            _bind(library, name)
    return library
