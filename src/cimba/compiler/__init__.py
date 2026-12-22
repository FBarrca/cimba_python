"""Per-class Numba compilation of model methods and handle operations."""

# Register the modeling language before Numba builds record attribute tables.
from . import handles as handles
from . import (
    draws as draws, inputs as inputs, observations as observations,
    processes as processes, queues as queues, resources as resources,
    solvers as solvers, spawning as spawning,
)
from .classes import CompiledClass, ModelCompileError, ensure
from .inheritance import Compilation

__all__ = ["Compilation", "CompiledClass", "ModelCompileError", "ensure", "handles"]
