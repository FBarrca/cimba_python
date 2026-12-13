"""Compare live ONNX, scikit-learn and SimPy predictions on identical order histories."""

import argparse
from hashlib import sha256
import json
from statistics import median
from time import perf_counter

import numpy as np
import onnxruntime as ort
from sklearn.ensemble import (
    GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

import cimba as cb
from benchmark.first_run import peak_memory


DAYS = 7
WEEKS = 4
HORIZON = np.arange(1, DAYS + 1)


class Weekly(cb.Model):
    orders: cb.Input[int] = cb.inputs.dist.dice(low=20, high=40, tag="orders")
    previous: cb.Output[int] = 30
    total: cb.Output[float] = 0.0

    @cb.function
    def forecast(self, orders: int) -> float:
        total = 0.0
        for day in range(1, DAYS + 1):
            total += orders + (orders - self.previous) * day / 16
        return total

    @cb.process
    def review(self):
        for _ in range(WEEKS):
            orders = self.orders.next()
            self.total += self.forecast(orders)
            self.previous = orders
            cb.hold(DAYS)


class Daily(Weekly):
    """Make one prediction per day with predict(orders, previous, day)."""

    estimate: cb.Input[float]

    @cb.function
    def forecast(self, orders: int) -> float:
        total = 0.0
        for day in range(1, DAYS + 1):
            total += self.estimate.predict(orders, self.previous, day)
        return total


class Path(Weekly):
    """Predict all seven days at once with predict_into(days, orders, previous)."""

    estimate: cb.Input[float]
    days: cb.Array[float] = cb.Array(DAYS)

    @cb.function
    def forecast(self, orders: int) -> float:
        self.estimate.predict_into(self.days, orders, self.previous)
        total = 0.0
        for demand in self.days:
            total += demand
        return total


def measure(model, replications, workers, repeats, reference):
    start = perf_counter()
    study = cb.Experiment(model, seed=844, replications=replications)
    first = study.run(workers=workers, on_failure="raise")
    first_ms = (perf_counter() - start) * 1000
    expected = first[model].total.values
    np.testing.assert_allclose(expected[0], reference, rtol=1e-12, atol=1e-12)
    requests = replications * WEEKS * (DAYS if isinstance(model, Daily) else 1)
    times = []
    for _ in range(repeats):
        start = perf_counter()
        result = study.run(workers=workers, on_failure="raise")
        times.append(perf_counter() - start)
        if result.meta.compile.misses:
            raise RuntimeError("unexpected recompilation")
        if result.meta.predictions.requests != requests:
            raise RuntimeError("unexpected request count")
        np.testing.assert_array_equal(result[model].total, expected)
    wall = median(times)
    return {
        "case": "onnx", "replications": replications, "workers": workers,
        "first_ms": first_ms, "compile_ms": first.meta.compile.wall_time * 1000,
        "warm_ms": wall * 1000, "values_per_second": replications * WEEKS * DAYS / wall,
        "requests": requests, "sha256": sha256(expected.tobytes()).hexdigest(), **peak_memory(),
    }


def histories(replications):
    model = Weekly()
    run = cb.Experiment(model, seed=844, replications=replications).run(workers=1, on_failure="raise")
    orders = run[model].orders
    return [[int(value) for value in orders.prefix(0, i)] for i in range(replications)]


def features(orders, path):
    current = np.asarray(orders, dtype=float)
    previous = np.roll(current, 1, axis=1)
    previous[:, 0] = 30
    rows = np.column_stack((current.ravel(), previous.ravel()))
    if path:
        return rows
    return np.column_stack((np.repeat(rows, DAYS, axis=0), np.tile(HORIZON, len(rows))))


def fit(name, path, trees, depth):
    rng = np.random.default_rng(128)
    orders = rng.integers(20, 41, size=(1024, WEEKS))
    rows = features(orders, path)
    current, previous = rows[:, :2].T
    if path:
        current, previous, day = current[:, None], previous[:, None], HORIZON
    else:
        day = rows[:, 2]
    targets = current + (current - previous) * day / 16
    targets += rng.normal(0, 2, size=targets.shape)
    if name == "linear":
        estimator = LinearRegression()
    elif name == "tree":
        estimator = DecisionTreeRegressor(max_depth=depth, random_state=19)
    elif name == "boosting":
        estimator = GradientBoostingRegressor(n_estimators=trees, max_depth=depth, random_state=19)
    elif name == "hist":
        estimator = HistGradientBoostingRegressor(max_iter=trees, max_depth=depth, random_state=19)
    elif name == "mlp":
        estimator = MLPRegressor(hidden_layer_sizes=(16, 8), solver="lbfgs", max_iter=500,
                                 random_state=19)
    else:
        estimator = RandomForestRegressor(n_estimators=trees, max_depth=depth, random_state=19,
                                          n_jobs=1)
    return estimator.fit(rows, targets)


def simpy_run(predict, orders, path, repeats, expected):
    import simpy

    def review(env, history):
        previous, total = 30, 0.0
        for current in history:
            if path:
                total += sum(map(float, predict([[current, previous]])[0]))
            else:
                total += sum(float(predict([[current, previous, day]])[0])
                             for day in range(1, DAYS + 1))
            previous = current
            yield env.timeout(DAYS)
        return total

    def simulate(history):
        env = simpy.Environment()
        return env.run(until=env.process(review(env, history)))

    # As in PyCimba, warm up before timing. SimPy gets the same histories as
    # Python integers up front, so its timed section excludes sampling.
    simulate(orders[0])
    times = []
    for _ in range(repeats):
        start = perf_counter()
        actual = [simulate(history) for history in orders]
        times.append(perf_counter() - start)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    values = len(orders) * WEEKS * DAYS
    return {"workers": 1, "replications": len(orders),
            "requests": values // (DAYS if path else 1),
            "warm_ms": 1000 * median(times), "values_per_second": values / median(times)}


def run(args, name, operation, orders):
    path = operation == "predict_into"
    estimator = fit(name, path, args.trees, args.depth)
    rows = features(orders, path)
    start = perf_counter()
    source = cb.inputs.sklearn(estimator, sessions=args.sessions)
    setup_ms = (perf_counter() - start) * 1000
    # Compare both runtimes against the exact bytes PyCimba gave the worker.
    data = source._model.graph
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    reference = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    xname = reference.get_inputs()[0].name

    def predict(rows):
        result = reference.run(None, {xname: np.asarray(rows, dtype=np.float32)})[0]
        return result.reshape(1, -1) if path else result.ravel()

    # Each unique feature row is evaluated separately in the reference runtime.
    # This avoids confusing differences from batching with conversion errors.
    # The timed simulations evaluate every request, including repeated rows.
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    converted = np.array([predict(row[None])[0] for row in unique], dtype=float)
    original = estimator.predict(unique)
    delta = np.abs(converted - original)
    np.testing.assert_allclose(converted, original, rtol=2e-5, atol=1e-5)
    native = converted[inverse.ravel()].reshape(len(orders), -1).sum(axis=1)
    python = original[inverse.ravel()].reshape(len(orders), -1).sum(axis=1)
    details = {"estimator": type(estimator).__name__, "operation": operation,
               "trees": estimator.n_iter_ if name == "hist" else getattr(estimator, "n_estimators", None),
               "max_depth": getattr(estimator, "max_depth", None),
               "graph_bytes": len(data), "max_abs_delta": float(delta.max())}

    for method in args.methods:
        if method in ("simpy", "simpy-onnx"):
            fn, expected = (predict, native) if method == "simpy-onnx" else (estimator.predict, python)
            report = simpy_run(fn, orders, path, args.repeats, expected)
            print(json.dumps({**details, "case": method, **report}), flush=True)
            continue
        model = Path() if path else Daily()
        model.estimate = source
        for workers in args.workers:
            report = measure(model, args.replications, workers, args.repeats, native)
            print(json.dumps({**details, "sessions": args.sessions, "setup_ms": setup_ms, **report}),
                  flush=True)


def _operation(name):
    """Accept old command lines while reporting the canonical operation."""
    return {"next": "predict", "fill": "predict_into"}.get(name, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimators", nargs="+", default=["linear", "forest"],
                        choices=("linear", "tree", "forest", "boosting", "hist", "mlp"))
    parser.add_argument("--methods", nargs="+", choices=("onnx", "simpy", "simpy-onnx"),
                        default=["onnx"])
    operations = ("predict", "predict_into")
    parser.add_argument("--operations", nargs="+", type=_operation, choices=operations,
                        default=operations)
    parser.add_argument("--workers", nargs="+", type=int, default=[16])
    parser.add_argument("--sessions", type=int, help="override PyCimba's automatic session limit")
    parser.add_argument("--trees", type=int, default=32)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--replications", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if (min(*args.workers, args.trees, args.depth, args.replications, args.repeats) < 1
            or args.sessions is not None and args.sessions < 1):
        parser.error("all counts must be positive")
    scalar_only = {"boosting", "hist"}
    if set(args.estimators) <= scalar_only and "predict" not in args.operations:
        parser.error("the boosting regressors support only the predict benchmark")
    orders = histories(args.replications)
    for name in args.estimators:
        for operation in dict.fromkeys(args.operations):
            if name in scalar_only and operation == "predict_into":
                continue
            run(args, name, operation, orders)


if __name__ == "__main__":
    main()
