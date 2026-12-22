"""The core install (numba + typing_extensions) works without the extras."""

import ast
from pathlib import Path
import subprocess
import sys
import textwrap


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "cimba"

# Loading the SciPy optimizer or converting a Pyomo model opts into its dependency.
FEATURE_MODULES = {*(PACKAGE / "optimize").glob("*.py"), PACKAGE / "solvers" / "pyomo.py"}
OPTIONAL = {"scipy", "statsmodels", "matplotlib", "sklearn", "skforecast", "skl2onnx", "onnxmltools", "lightgbm", "onnx", "onnxruntime",
            "pyomo", "highsbox"}


def test_optional_dependencies_stay_out_of_core_module_imports():
    for path in PACKAGE.rglob("*.py"):
        if path in FEATURE_MODULES:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Try):
                nodes = node.body
            else:
                nodes = [node]
            for stmt in nodes:
                names = []
                if isinstance(stmt, ast.Import):
                    names = [alias.name for alias in stmt.names]
                elif isinstance(stmt, ast.ImportFrom) and stmt.module and stmt.level == 0:
                    names = [stmt.module]
                for name in names:
                    assert name.split(".")[0] not in OPTIONAL, (path, name)
                    assert name not in {"cimba.analysis", "cimba.optimize"}, (path, name)


SCRIPT = textwrap.dedent("""
    import importlib.abc
    import sys

    BLOCKED = {"scipy", "statsmodels", "sklearn", "skforecast", "skl2onnx", "onnxmltools", "lightgbm", "onnx", "onnxruntime",
               "pyomo", "highsbox"}

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Block())

    import cimba as cb
    from cimba import inputs
    import numpy as np

    try:
        inputs.sklearn(object())
    except ImportError as exc:
        assert "pycimba[sklearn]" in str(exc)
    else:
        raise AssertionError("inputs.sklearn requires the sklearn extra")

    try:
        cb.solvers.highs(object())
    except ImportError as exc:
        assert "pycimba[highs]" in str(exc)
    else:
        raise AssertionError("solvers.highs requires the highs extra")

    cost = cb.Samples(np.array([[1., 2., np.nan], [3., 6., 8.]]))
    np.testing.assert_array_equal(cost.mean(), [1.5, 17/3])
    assert cost.quantile(.5)[1] == 6.
    assert cost.summary().count.tolist() == [2, 3]
    assert np.isclose(cost.std()[0], np.sqrt(.5))
    paired = cost.compare(a=0, b=1)
    assert paired.count == 2 and paired.difference == 3.
    assert not {"cimba.analysis", "numba", "scipy", "statsmodels"} & sys.modules.keys()

    class Queue(cb.Model):
        interarrival: cb.Input[float] = inputs.dist.exponential(mean=1 / 0.75)
        service_time: cb.Input[float] = inputs.dist.exponential(mean=1.0)
        line: cb.Container
        mean_line: cb.Output[float]

        @cb.process
        def arrivals(self):
            while True:
                cb.hold(self.interarrival.next())
                self.line.put(1)

        @cb.process
        def server(self):
            while True:
                self.line.get(1)
                cb.hold(self.service_time.next())

        @cb.on_end
        def measure(self):
            self.mean_line = self.line.mean_level()

    model = Queue()
    results = cb.Experiment(model, replications=2,
                            window=cb.Window(duration=100.0), seed=1).run()
    assert results[model].mean_line.shape[-1] == 2
    assert results[model].mean_line.summary().count.tolist() == [2]

    def forecast(rng, n):
        return rng.random(n)

    class Cases(cb.Model):
        workload: cb.IndexedInput[float] = cb.IndexedInput(size=2)
        value: cb.Output[float]

        @cb.process
        def read(self):
            self.value = self.workload[1]

    cases = Cases()
    cases.workload = inputs.generated(forecast, record=True)
    out = cb.Experiment(cases).run(workers=1, on_failure="raise")[cases]
    assert out.value[0, 0] == out.workload.realization(0, 0).values[1]

    loaded = sorted(name for name in sys.modules if name.split(".")[0] in BLOCKED)
    assert not loaded, loaded

    for feature, attempt in [
        ("stats", lambda: cost.summary().confidence_interval(.95)),
        ("stats", lambda: paired.confidence_interval(.95)),
        ("analysis", lambda: cb.analysis.check_input(inputs.trace([1., 2.]), reference=[1., 2.])),
        ("optimize", lambda: cb.Optimization),
        ("optimize", lambda: __import__("cimba.optimize")),
    ]:
        try:
            attempt()
        except ModuleNotFoundError as error:
            assert f'pycimba[{feature}]' in str(error), error
        else:
            raise AssertionError(f"{feature} imported without its extra")
    print("ok")
""")


def test_core_runs_without_scipy_or_statsmodels():
    done = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True,
                          text=True, cwd=ROOT, timeout=600)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("ok")


def test_features_load_lazily_from_the_package():
    import cimba as cb
    from cimba.optimize import Optimization

    assert cb.Optimization is Optimization
    assert {"analysis", "optimize", "Optimization"} <= set(dir(cb))


def test_core_statistics_are_numpy_only_even_when_scipy_is_installed():
    code = textwrap.dedent("""
        import sys
        import warnings
        import cimba as cb
        import numpy as np

        costs = cb.Samples(np.arange(20).reshape(2, 10))
        costs.mean(), costs.std(), costs.quantile(.95)
        summary = costs.summary()
        comparison = costs.compare(a=0, b=1)
        assert not {"scipy", "statsmodels", "numba", "cimba.analysis"} & sys.modules.keys()
        summary.confidence_interval(.95)
        comparison.confidence_interval(.95)
        assert "scipy.special" in sys.modules
        assert "statsmodels" not in sys.modules
        assert cb.Optimization is cb.optimize.Optimization
        assert "cimba.analysis" not in sys.modules
        assert "statsmodels" not in sys.modules
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always", DeprecationWarning)
            assert cb.analysis.InputCheck and cb.analysis.JointInputCheck
            assert any("cimba.analysis" in str(w.message) and "0.13" in str(w.message)
                       for w in seen if w.category is DeprecationWarning)
    """)
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=120)
