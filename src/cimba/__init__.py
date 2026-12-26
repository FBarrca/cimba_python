"""PyCimba runs discrete-event simulation models written as Python classes.

PyCimba is an independent project that uses the Cimba C library written by
Asbjørn M. Bonvik.
"""

from typing import TYPE_CHECKING

from . import inputs, random, solvers
from .modeling import (
    Array, Condition, Container, Dataset, acquire_any, Decision, FractionalContainer, IndexedInput, Input, Model, Output, Param,
    PriorityStore, Process, Ref, Resource, Scheduled, Series, SolveStatus, Store,
    end_trial, event,
    function, hold, is_dynamic, log, now, on_end, on_start, options, predicate, process, release, schedule,
    decision, spawn, suspend, sweep, sweeps, this_process,
)
from .results import PairedComparison, Results, Samples, SampleSummary, Signal

if TYPE_CHECKING:
    from . import optimize as optimize
    from .experiments import Experiment as Experiment, Window as Window
    from .optimize import Constraint as Constraint, Optimization as Optimization, OptimizationStatus as OptimizationStatus

__version__ = "0.13.0"

__all__ = [
    "Model", "Param", "Output", "Input", "Series", "IndexedInput", "Ref", "Array",
    "SolveStatus",
    "Container", "FractionalContainer", "Store", "PriorityStore", "Resource", "Condition",
    "Dataset", "Process", "Scheduled", "process", "on_start", "on_end",
    "predicate", "event", "function", "acquire_any", "hold", "now", "suspend", "spawn", "release",
    "is_dynamic", "schedule", "this_process", "log", "end_trial", "sweep", "sweeps", "options",
    "Experiment", "Window", "Decision", "decision", "Results", "Samples", "Signal",
    "SampleSummary", "PairedComparison", "inputs", "solvers",
    "random", "engine_version", "set_engine_log_level",
    "cache_info", "clear_cache", "__version__",
]


# Using Samples alone needs no JIT. Loading the experiment runner also
# registers the modeling language with Numba, which probes for SciPy.
_FEATURES = {"Experiment": "experiments", "Window": "experiments",
             "optimize": "optimize", "Optimization": "optimize",
             "Constraint": "optimize", "OptimizationStatus": "optimize"}


def __getattr__(name: str):
    feature = _FEATURES.get(name)
    if name == "analysis":
        raise AttributeError("cimba.analysis was removed in 0.13.0. Use Samples methods and see MIGRATION.md")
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
    from .engine.library import load

    return load().cimba_version().decode("utf-8")


def set_engine_log_level(flags: int) -> None:
    """Set the native engine's category bitmask for subsequent runs."""
    from .engine.library import load

    if not 0 <= flags <= 0xFFFFFFFF:
        raise ValueError("log flags must fit a 32-bit unsigned integer")
    library = load()
    library.cpy_logger_flags_off(0xFFFFFFFF)
    if flags:
        library.cpy_logger_flags_on(flags)


def cache_info():
    """Report in-memory class compilation cache usage."""
    from .compiler import classes

    return classes.cache_info()


def clear_cache() -> None:
    """Clear compilation lookups. Live experiments keep their callbacks."""
    from .compiler import classes

    classes.clear_cache()
