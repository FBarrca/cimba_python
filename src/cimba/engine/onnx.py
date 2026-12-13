"""Lifetime of a native ONNX graph and its worker sessions."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from weakref import finalize

from .abi import EstimatorKind
from .library import load

# Extra sessions reduce contention on small graphs. Bound replication by
# serialized size so large models share their weights across the workers.
# This is a sizing heuristic. Runtime memory also includes optimized weights.
_EXTRA_GRAPH_BYTES = 16 << 20
LIBRARY_VARIABLE = "CIMBA_ONNXRUNTIME_LIBRARY"


def _wheel_library() -> str:
    """Find the standalone library without loading the Python inference engine."""
    try:
        spec = find_spec("onnxruntime")
    except ModuleNotFoundError:
        spec = None
    if spec is not None and spec.origin:
        capi = Path(spec.origin).parent / "capi"
        for pattern in ("libonnxruntime.so*", "libonnxruntime*.dylib", "onnxruntime.dll"):
            for path in capi.glob(pattern):
                if "providers" not in path.name:
                    return str(path)
    raise ImportError("inputs.sklearn requires the ONNX Runtime C library. "
                      f'Run pip install "pycimba[sklearn]" or set {LIBRARY_VARIABLE} to its path.')


@lru_cache(maxsize=1)
def _runtime() -> ctypes.CDLL:
    # The wheel layout is private. Allow the user to select another library.
    path = os.environ.get(LIBRARY_VARIABLE) or _wheel_library()
    try:
        runtime = ctypes.CDLL(path)
        runtime.OrtGetApiBase.argtypes = ()
        runtime.OrtGetApiBase.restype = ctypes.c_void_p
    except (OSError, AttributeError) as exc:
        raise ImportError(f"Cannot load the ONNX Runtime C library at {path!r}: {exc}. "
                          f"Set {LIBRARY_VARIABLE} to a compatible library.") from exc
    return runtime


class Model:
    """One graph, shared by copies of a model default and reused across runs."""

    def __init__(self, graph: bytes, output: str | None, sessions: int | None,
                 kind: EstimatorKind, names: tuple[str, ...]):
        self._runtime = _runtime()
        self.graph = graph  # C borrows these bytes when it adds another session.
        self._sessions = sessions if sessions is not None else 1 + _EXTRA_GRAPH_BYTES // len(graph)
        api = load()
        features = ctypes.c_uint64()
        error = ctypes.create_string_buffer(1024)
        # Like the graph bytes, the array and its UTF-8 strings are borrowed by C.
        self._names = (ctypes.c_char_p * len(names))(*(name.encode() for name in names))
        address = api.cpy_onnx_create(
            self._runtime.OrtGetApiBase(), graph, len(graph),
            output.encode() if output is not None else None, kind, self._names, len(names),
            ctypes.byref(features),
            error, len(error))
        if not address:
            raise ValueError(error.value.decode(errors="replace"))
        finalize(self, api.cpy_onnx_release, address)
        self.address: int = address
        self.features = features.value

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def prepare(self, workers: int, trials: int) -> None:
        # The snapshot execution lock covers this call and all uses of the
        # cached tensors. A retry or a small chunk can use fewer workers.
        limit = min(self._sessions, trials, 2**32 - 1)
        error = ctypes.create_string_buffer(1024)
        if not load().cpy_onnx_prepare(self.address, workers, limit, error, len(error)):
            raise RuntimeError(f"ONNX Runtime: {error.value.decode(errors='replace')}")
