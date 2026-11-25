"""The core install (numba + typing_extensions) works without the extras."""

import ast
from pathlib import Path
import subprocess
import sys
import textwrap


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "cimba"

# Modules allowed to import scipy/statsmodels at module level. Every other
# module must import them inside the function that needs them, or not at all.
FEATURE_MODULES = {
    PACKAGE / "analysis" / "__init__.py",
    *(PACKAGE / "optimize").glob("*.py"),
}
OPTIONAL = {"scipy", "statsmodels", "matplotlib"}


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

    BLOCKED = {"scipy", "statsmodels"}

    class Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {name!r}", name=name)
            return None

    sys.meta_path.insert(0, Block())

    import cimba as cb
    from cimba import inputs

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

    # Resampling sources need no extra.
    inputs.bootstrap
    inputs.fitted.residual([1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0], trend=1)

    loaded = sorted(name for name in sys.modules if name.split(".")[0] in BLOCKED)
    assert not loaded, loaded

    for feature, attempt in [
        ("analysis", lambda: cb.analysis),
        ("optimize", lambda: cb.Optimization),
        ("optimize", lambda: __import__("cimba.optimize")),
        ("analysis", lambda: inputs.fit([1.0, 2.0, 3.0])),
        ("analysis", lambda: inputs.fitted.sieve(list(range(20)))),
    ]:
        try:
            attempt()
        except ModuleNotFoundError as error:
            assert f'cimba[{feature}]' in str(error), error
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
    assert cb.analysis.summary is not None
    assert {"analysis", "optimize", "Optimization"} <= set(dir(cb))
