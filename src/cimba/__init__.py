"""Object-addressed discrete-event models and source-agnostic inputs."""

from typing import TYPE_CHECKING

from . import inputs, random
from .modeling import (
    Array, Condition, Container, Dataset, acquire_any, Decision, FractionalContainer, Input, Model, Output, Param,
    PriorityStore, Process, Ref, Resource, Scheduled, Series, Store, end_trial, event,
    function, hold, is_dynamic, log, now, on_end, on_start, options, predicate, process, release, schedule,
    decision, spawn, suspend, sweep, sweeps, this_process,
)
from .experiments import Experiment, Window
from .results import Results, Samples, Signal

if TYPE_CHECKING:
    from . import analysis, optimize
    from .optimize import Optimization

__version__ = "0.10.0"

__all__ = [
    "Model", "Param", "Output", "Input", "Series", "Ref", "Array",
    "Container", "FractionalContainer", "Store", "PriorityStore", "Resource", "Condition",
    "Dataset", "Process", "Scheduled", "process", "on_start", "on_end",
    "predicate", "event", "function", "acquire_any", "hold", "now", "suspend", "spawn", "release",
    "is_dynamic", "schedule", "this_process", "log", "end_trial", "sweep", "sweeps", "options",
    "Experiment", "Window", "Decision", "decision", "Results", "Samples", "Signal", "inputs",
    "random", "engine_version", "set_engine_log_level",
    "cache_info", "clear_cache", "__version__",
]


# Feature subpackages load on first access so the core install needs neither
# scipy nor statsmodels: ``pip install "cimba[analysis]"`` / ``"cimba[optimize]"``.
_FEATURES = {"analysis": "analysis", "optimize": "optimize", "Optimization": "optimize"}


def __getattr__(name: str):
    feature = _FEATURES.get(name)
    if feature is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(f".{feature}", __name__)
    value = module if name == feature else getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_FEATURES))


def engine_version() -> str:
    """Version of the bundled Cimba engine."""
    import ctypes
    from .engine.library import load

    library = load()
    library.cimba_version.restype = ctypes.c_char_p
    return library.cimba_version().decode("utf-8")


def set_engine_log_level(flags: int) -> None:
    """Set the native engine's category bitmask for subsequent runs."""
    import ctypes
    from .engine.library import load

    if not 0 <= flags <= 0xFFFFFFFF:
        raise ValueError("log flags must fit a 32-bit unsigned integer")
    library = load()
    library.cpy_logger_flags_off.argtypes = (ctypes.c_uint32,)
    library.cpy_logger_flags_on.argtypes = (ctypes.c_uint32,)
    library.cpy_logger_flags_off(0xFFFFFFFF)
    if flags:
        library.cpy_logger_flags_on(flags)


def cache_info():
    """Report in-memory class compilation cache usage."""
    from .compiler.classes import ensure

    return ensure.cache_info()


def clear_cache() -> None:
    """Discard compiled class callbacks after current runs have finished."""
    from .compiler.classes import ensure

    ensure.cache_clear()
