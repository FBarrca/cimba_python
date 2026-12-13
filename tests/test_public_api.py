"""Public signatures captured before the execution refactor.

For an intentional public API change, inspect the diff from
`uv run python tests/test_public_api.py > tests/public_api.txt`.
"""

from importlib.util import find_spec
import inspect
import warnings
from pathlib import Path

import cimba as cb
from cimba import diagrams, inputs, optimize, random
from cimba.compiler import ModelCompileError
from cimba.experiments.run import ExperimentConfigError, TrialsFailed
from cimba.modeling import NotInCompiledCode
from cimba.results import InputRecord, RunMeta, TrialFailure
from cimba.schema import ModelDefinitionError


def _surface(name, obj):
    if inspect.isfunction(obj):
        yield f"{name}{inspect.signature(obj)}"
    elif inspect.isclass(obj):
        # Built-in bases (including exceptions and Protocol) can expose
        # different interpreter-specific signatures across Python versions.
        if ("__init__" in vars(obj) and inspect.isfunction(obj.__init__)
                and obj.__init__.__module__.startswith("cimba")):
            yield f"{name}{inspect.signature(obj)}"
        else:
            yield name
        for member in sorted(vars(obj)):
            if member.startswith("_") and member not in {
                "__getitem__", "__setitem__", "__array__", "__array_ufunc__",
            }:
                continue
            value = getattr(obj, member)
            if inspect.isfunction(value) or inspect.ismethod(value):
                yield f"{name}.{member}{inspect.signature(value)}"
            elif isinstance(value, property):
                yield f"{name}.{member}"
    else:
        yield name


def public_api():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="cimba.analysis is deprecated", category=DeprecationWarning)
        analysis = cb.analysis
    for module in (cb, inputs, inputs.dist,
                   random, diagrams, optimize, analysis):
        names = getattr(module, "__all__", None)
        if names is None:
            names = [name for name, value in vars(module).items()
                     if not name.startswith("_") and getattr(value, "__module__", None) == module.__name__]
        for name in sorted(names):
            yield from _surface(f"{module.__name__}.{name}", getattr(module, name))
    for value in (InputRecord, RunMeta, TrialFailure):
        yield from _surface(f"cimba.results.{value.__name__}", value)
    yield from _surface("cimba.Resource.capture", cb.Resource.capture)


def test_public_api():
    expected = Path(__file__).with_name("public_api.txt").read_text().splitlines()
    assert list(public_api()) == expected
    assert {"dist", "trace", "generated", "sklearn"} <= set(inputs.__all__)
    for name in ("bootstrap", "fit", "fitted", "FitResult"):
        assert name not in inputs.__all__ and not hasattr(inputs, name)
    for module in ("bootstrap", "fit", "fitted", "decompose"):
        assert find_spec(f"cimba.inputs.{module}") is None
    assert "onnx" not in inputs.__all__ and not hasattr(inputs, "onnx")
    assert cb.Optimization is optimize.Optimization
    assert {"analysis", "optimize", "Optimization"} <= set(dir(cb))
    assert issubclass(ExperimentConfigError, ValueError)
    assert issubclass(ModelDefinitionError, ValueError)
    assert issubclass(inputs.InputError, ValueError)
    assert issubclass(TrialsFailed, RuntimeError)
    assert issubclass(ModelCompileError, RuntimeError)
    assert issubclass(NotInCompiledCode, RuntimeError)


if __name__ == "__main__":
    print(*public_api(), sep="\n")
