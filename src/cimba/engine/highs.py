"""Lifetime of a native optimization problem and its HiGHS instances."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from weakref import finalize

import numpy as np

from .library import load

LIBRARY_VARIABLE = "CIMBA_HIGHS_LIBRARY"

# In the order of cpy_highs_api
FUNCTIONS = (
    "create", "destroy", "setBoolOptionValue", "setIntOptionValue", "setDoubleOptionValue",
    "setStringOptionValue", "passLp", "passMip", "changeObjectiveOffset",
    "changeColsCostByRange", "changeColsBoundsByRange", "changeRowsBoundsByRange",
    "changeCoeff", "run", "getModelStatus", "getIntInfoValue", "getSolution",
    "getObjectiveValue",
)


def _wheel_library() -> str:
    """The shared library in the highsbox wheel. highspy hides the C functions."""
    try:
        spec = find_spec("highsbox")
    except ModuleNotFoundError:
        spec = None
    if spec is not None and spec.origin:
        root = Path(spec.origin).parent / "highs_dist"
        for pattern in ("lib/libhighs.so*", "lib/libhighs*.dylib", "bin/highs.dll"):
            for path in sorted(root.glob(pattern)):
                return str(path)
    raise ImportError("solvers.highs requires the HiGHS C library. "
                      f'Run pip install "pycimba[highs]" or set {LIBRARY_VARIABLE} to its path.')


@lru_cache(maxsize=1)
def _runtime() -> tuple[ctypes.CDLL, ctypes.Array]:
    path = os.environ.get(LIBRARY_VARIABLE) or _wheel_library()
    try:
        library = ctypes.CDLL(path)
        library.Highs_getSizeofHighsInt.restype = ctypes.c_int
        library.Highs_getSizeofHighsInt.argtypes = (ctypes.c_void_p,)
        width = library.Highs_getSizeofHighsInt(None)
        table = (ctypes.c_void_p * len(FUNCTIONS))(*(
            ctypes.cast(getattr(library, f"Highs_{name}"), ctypes.c_void_p).value
            for name in FUNCTIONS))
    except (OSError, AttributeError) as exc:
        raise ImportError(f"Cannot load the HiGHS C library at {path!r}: {exc}. "
                          f"Set {LIBRARY_VARIABLE} to a compatible library.") from exc
    if width != 4:
        raise ImportError(f"The HiGHS library at {path!r} uses 64-bit indices. "
                          f"Set {LIBRARY_VARIABLE} to a build with 32-bit indices.")
    return library, table


class _Member(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("dimensions", ctypes.c_int64),
                ("first", ctypes.c_void_p), ("extent", ctypes.c_void_p),
                ("slots", ctypes.c_void_p)]


class _Program(ctypes.Structure):
    _fields_ = [
        *((name, ctypes.c_int32) for name in (
            "parameters", "columns", "rows", "nonzeros",
            "maximize", "warm_start", "node_limit", "varying_count")),
        ("mip_gap", ctypes.c_double),
        *((name, ctypes.c_void_p) for name in (
            "map_start", "map_index", "map_value", "column_start", "entry_row",
            "entry_column", "integrality", "varying", "members")),
        ("member_count", ctypes.c_int64),
        ("initial", ctypes.c_void_p),
    ]


class Problem:
    """A problem shared by every trial, with one HiGHS instance per worker."""

    def __init__(self, *, parameters: int, columns: int, rows: int, maximize: bool,
                 warm_start: bool, mip_gap: float, node_limit: int | None,
                 arrays: dict[str, np.ndarray | None],
                 members: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]):
        self._runtime = _runtime()
        # C borrows every array for the lifetime of the native problem.
        self._arrays = arrays
        self._members = members
        table = (_Member * max(1, len(members)))(*(
            _Member(name.encode(), len(first), first.ctypes.data, extent.ctypes.data,
                    slots.ctypes.data) for name, first, extent, slots in members))
        varying, entries = arrays["varying"], arrays["entry_row"]
        assert varying is not None and entries is not None
        program = _Program(
            parameters=parameters, columns=columns, rows=rows, nonzeros=len(entries),
            maximize=maximize, warm_start=warm_start,
            node_limit=-1 if node_limit is None else node_limit,
            varying_count=len(varying), mip_gap=mip_gap,
            members=ctypes.addressof(table), member_count=len(members),
            **{name: None if array is None else array.ctypes.data
               for name, array in arrays.items()})
        self._table = table
        api = load()
        address = api.cpy_solver_create(self._runtime[1], ctypes.byref(program))
        if not address:
            raise MemoryError("cannot allocate the optimization problem")
        finalize(self, api.cpy_solver_release, address)
        self.address: int = address

    def prepare(self, workers: int) -> None:
        """Called under the experiment execution lock."""
        error = ctypes.create_string_buffer(256)
        if not load().cpy_solver_prepare(self.address, workers, error, len(error)):
            raise RuntimeError(error.value.decode(errors="replace"))
