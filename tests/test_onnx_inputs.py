"""Fitted predictors and the native runtime that evaluates converted models."""

from copy import copy, deepcopy
import ctypes
from ctypes import CDLL
from ctypes.util import find_library
import gc
import sys
import weakref

import numpy as np
import pytest

import cimba as cb
from cimba.engine import runtime as engine_runtime
from cimba.engine.abi import EstimatorKind
from cimba.inputs import InputError
from cimba.inputs.predictions import _bind
from cimba.schema import ModelDefinitionError


graph = pytest.importorskip("onnx")
runtime = pytest.importorskip("onnxruntime")
converter = pytest.importorskip("skl2onnx")
linear = pytest.importorskip("sklearn.linear_model")
ensemble = pytest.importorskip("sklearn.ensemble")
tree = pytest.importorskip("sklearn.tree")
pipeline = pytest.importorskip("sklearn.pipeline")
preprocessing = pytest.importorskip("sklearn.preprocessing")
network = pytest.importorskip("sklearn.neural_network")
neighbors = pytest.importorskip("sklearn.neighbors")
svm = pytest.importorskip("sklearn.svm")
gaussian = pytest.importorskip("sklearn.gaussian_process")


def _native_source(model, *, output=None, record=False):
    """Exercise native edge cases with synthetic graphs a fitted model cannot produce."""
    return _bind(model, EstimatorKind.GRAPH, output=output, sessions=None, record=record)


def _linear_source(slope=1., **options):
    fitted = linear.LinearRegression(fit_intercept=False).fit([[1.]], [slope])
    return cb.inputs.sklearn(fitted, **options)


def predict(source, rows):
    options = runtime.SessionOptions()
    options.intra_op_num_threads = 1
    options.log_severity_level = 3
    session = runtime.InferenceSession(source._model.graph, options,
                                       providers=["CPUExecutionProvider"])
    x, = session.get_inputs()
    dtype = np.float32 if x.type == "tensor(float)" else np.float64
    return np.array([session.run(None, {x.name: np.array([r], dtype=dtype)})[0].ravel()
                     for r in rows])


def unary(op="Identity", *, dtype=graph.TensorProto.DOUBLE, shape=(None, 1)):
    x = graph.helper.make_tensor_value_info("x", dtype, shape)
    y = graph.helper.make_tensor_value_info("y", dtype, shape)
    node = graph.helper.make_node(op, ["x"], ["y"])
    return graph.helper.make_model(graph.helper.make_graph([node], "test", [x], [y]),
                                   opset_imports=[graph.helper.make_opsetid("", 18)],
                                   ir_version=8)


def training():
    rng = np.random.default_rng(7)
    rows = rng.uniform(-1, 1, (160, 3))
    rows[:, 1] = rng.integers(-2, 3, len(rows))
    rows[:, 2] = rows[:, 2] > 0
    state, orders, delayed = rows.T
    return rows, state / 3 + orders / 5 + delayed / 8 + orders * delayed / 10


class Review(cb.Model):
    forecast: cb.Input[float]
    orders: cb.Input[int] = cb.inputs.dist.dice(low=1, high=5)
    state: cb.Output[float] = 0.0
    remaining: cb.Output[int] = 0

    @cb.process
    def update(self):
        for i in range(13):
            self.state = self.forecast.predict(self.state, self.orders.next() - 3, i % 2 == 0)
            cb.hold(1)
        self.remaining = self.forecast.remaining()


@pytest.mark.parametrize("estimator", [
    linear.LinearRegression(fit_intercept=False), linear.Ridge(), linear.RidgeCV(),
    linear.Lasso(alpha=.01), linear.LassoCV(), linear.ElasticNet(alpha=.01),
    linear.ElasticNetCV(), linear.SGDRegressor(random_state=7),
    tree.DecisionTreeRegressor(random_state=7), tree.ExtraTreeRegressor(random_state=7),
    ensemble.RandomForestRegressor(n_estimators=37, random_state=7),
    ensemble.ExtraTreesRegressor(n_estimators=7, random_state=7),
    ensemble.GradientBoostingRegressor(n_estimators=33, learning_rate=.25, random_state=7),
    ensemble.HistGradientBoostingRegressor(max_iter=5, random_state=7),
    network.MLPRegressor(hidden_layer_sizes=(4,), solver="lbfgs", max_iter=500, random_state=7),
    neighbors.KNeighborsRegressor(),
    svm.SVR(),
    gaussian.GaussianProcessRegressor(alpha=.01),
    pipeline.make_pipeline(preprocessing.StandardScaler(), tree.DecisionTreeRegressor(random_state=7)),
    pipeline.make_pipeline(preprocessing.StandardScaler(with_mean=False), linear.Ridge()),
    pipeline.make_pipeline(preprocessing.StandardScaler(with_std=False), linear.LinearRegression()),
], ids=lambda m: type(m).__name__)
def test_native_scores_match_onnxruntime_with_live_feedback(estimator):
    x, y = training()
    estimator.fit(x, y)
    model = Review()
    source = cb.inputs.sklearn(estimator, record=True)
    model.forecast = source
    experiment = cb.Experiment(model, seed=5, replications=17)
    single = experiment.run(workers=1, on_failure="raise")
    parallel = experiment.run(workers=5, on_failure="raise")
    assert parallel.meta.compile.misses == 0
    assert parallel.meta.predictions.requests == 17 * 13
    np.testing.assert_array_equal(single[model].state, parallel[model].state)
    assert (parallel[model].remaining == -1).all()
    record = parallel[model].forecast
    rows, values = [], []
    for r in range(17):
        calls = record.requests(0, r)
        assert calls == single[model].forecast.requests(0, r)
        assert calls[1].features[0] == calls[0].values[0]
        assert [c.time for c in calls] == list(range(13))
        assert tuple(map(type, calls[0].features)) == (float, int, bool)
        rows.extend(c.features for c in calls)
        values.extend(c.values[0] for c in calls)
    np.testing.assert_array_equal(values, predict(source, rows).ravel())
    np.testing.assert_allclose(values, estimator.predict(np.asarray(rows)), rtol=2e-5, atol=1e-5)


class Forecast(cb.Model):
    source: cb.Input[float]
    path: cb.Array[float] = cb.Array(3)
    total: cb.Output[float] = 0.0

    @cb.process
    def read(self):
        for i in range(4):
            self.source.predict_into(self.path, 0.25, i - 2, i > 0)
            for x in self.path:
                self.total += x
            cb.hold(2)


@pytest.mark.parametrize("estimator", [
    linear.LinearRegression(fit_intercept=False), linear.Ridge(),
    tree.DecisionTreeRegressor(random_state=4),
    ensemble.RandomForestRegressor(n_estimators=19, random_state=4),
    ensemble.ExtraTreesRegressor(n_estimators=16, random_state=4),
    network.MLPRegressor(hidden_layer_sizes=(4,), solver="lbfgs", max_iter=500, random_state=7),
], ids=lambda m: type(m).__name__)
def test_multioutput_predict_into_and_strict_replay(estimator):
    x, y = training()
    estimator.fit(x, np.column_stack((y, -y, 3 * y + 1)))
    model = Forecast()
    source = cb.inputs.sklearn(estimator, record=True)
    model.source = source
    result = cb.Experiment(model, replications=5).run(workers=3, on_failure="raise")
    record = result[model].source
    calls = record.requests(0, 0)
    expected = predict(source, [c.features for c in calls]).astype(float)
    np.testing.assert_allclose(record.prefix(0, 0), expected.ravel(), atol=1e-12)
    np.testing.assert_allclose(result[model].total, expected.sum(), atol=1e-12)
    assert (record.consumed == 12).all()
    assert result.meta.predictions.requests == 20
    assert all(c.operation == "predict_into" for c in calls)
    model.source = record.realization(0, 0)
    replayed = cb.Experiment(model).run(on_failure="raise")
    assert replayed[model].source.requests(0, 0) == calls
    assert replayed.meta.predictions.requests == 0


def test_dynamic_column_vector_can_change_width_across_requests():
    class Dynamic(cb.Model):
        source: cb.Input[float]
        result: cb.Output[float] = 0.0
        path: cb.Array[float] = cb.Array(3)

        @cb.process
        def read(self):
            self.result = self.source.predict(1)
            self.source.predict_into(self.path, 3)
            self.result += self.path[2] + self.source.predict(1)

    h, t = graph.helper, graph.TensorProto
    inputs = [h.make_tensor_value_info("width", t.DOUBLE, [1])]
    outputs = [h.make_tensor_value_info("values", t.DOUBLE, [None, 1])]
    nodes = [
        h.make_node("Cast", ["width"], ["n"], to=t.INT64),
        h.make_node("Concat", ["n", "one"], ["shape"], axis=0),
        h.make_node("Expand", ["width", "shape"], ["values"]),
    ]
    one = h.make_tensor("one", t.INT64, [1], [1])
    model = Dynamic()
    model.source = _native_source(h.make_model(
        h.make_graph(nodes, "column", inputs, outputs, [one]),
        opset_imports=[h.make_opsetid("", 18)], ir_version=8), record=True)
    run = cb.Experiment(model, replications=10).run(workers=2, on_failure="raise")
    assert (run[model].result == 5.).all()
    assert run[model].source.prefix(0, 0).tolist() == [1., 3., 3., 3., 1.]


class Scalar(cb.Model):
    source: cb.Input[float]
    x: cb.Param[float] = 1.0
    result: cb.Output[float]

    @cb.on_start
    def read(self):
        self.result = self.source.predict(self.x)


def test_sklearn_captures_the_fitted_estimator_once(monkeypatch):
    x = [[0.], [1.]]
    estimator = tree.DecisionTreeRegressor().fit(x, [2., 4.])
    source = cb.inputs.sklearn(estimator, sessions=1, record=True, metadata={"unit": "hours"})
    assert source.describe()["method"] == "sklearn"
    assert not hasattr(source, "onnx_bytes") and not hasattr(source, "output")
    assert "output" not in source.describe()
    assert source.describe()["metadata"] == {"unit": "hours"}
    assert source.describe()["sessions"] == 1
    estimator.fit(x, [3., 9.])
    model = Scalar()
    model.source = cb.sweep(source, cb.inputs.sklearn(estimator))

    def unexpected(*args, **kwargs):
        pytest.fail("the simulation called Python for conversion or prediction")

    monkeypatch.setattr(converter, "to_onnx", unexpected)
    monkeypatch.setattr(estimator, "predict", unexpected)
    study = cb.Experiment(model, replications=4)
    for workers in (1, 3):
        result = study.run(workers=workers, on_failure="raise")
        np.testing.assert_array_equal(result[model].result[:, 0], [4., 9.])
        assert result[model].source.requests(0, 0)[0].values == (4.,)


def test_source_is_a_snapshot_shared_by_model_defaults():
    metadata = {"version": [1]}
    estimator = linear.LinearRegression().fit([[0.], [1.]], [0., 1.])
    source = cb.inputs.sklearn(estimator, metadata=metadata)
    metadata["version"].append(2)
    estimator.coef_.fill(-1.)
    assert source.fingerprint != cb.inputs.sklearn(estimator).fingerprint
    model = Scalar()
    model.source = deepcopy(source)
    assert model.source._model is copy(source._model)
    points = [1., 1.5, 2.]
    model.x = cb.sweep(*points)
    result = cb.Experiment(model).run(workers=2, on_failure="raise")
    np.testing.assert_array_equal(result[model].result[:, 0], points)
    record = result[model].source
    assert record.source[0]["metadata"]["version"] == (1,)
    assert record.source[0]["method"] == "sklearn"
    assert record.source[0]["sha256"] == source.fingerprint
    with pytest.raises(InputError, match="record=True"):
        record.requests(0, 0)


def test_sklearn_requires_a_fitted_model_even_for_valid_graphs(tmp_path):
    model = unary()
    data = model.SerializeToString()
    path = tmp_path / "model.onnx"
    path.write_bytes(data)
    for value in (model, data, path, str(path)):
        with pytest.raises(InputError, match="fitted estimator"):
            cb.inputs.sklearn(value)


def test_native_session_lifetime_and_results(monkeypatch):
    from cimba.engine.onnx import load

    library = load()
    release = library.cpy_onnx_release
    released = []

    def finalizer(address):
        released.append(address)
        release(address)

    monkeypatch.setattr(library, "cpy_onnx_release", finalizer)
    model = Scalar()
    model.source = _linear_source(record=True)
    ref = weakref.ref(model.source._model)
    address = ref().address
    study = cb.Experiment(model, replications=10)
    model.source = cb.inputs.trace([2.0])
    gc.collect()
    assert ref() is not None
    record = study.run(workers=4, on_failure="raise")[model].source
    del study
    gc.collect()
    assert ref() is None and released == [address]
    assert record.requests(0, 1)[0].values == (1.,)


def test_session_limit_and_repeated_sweep_bindings(monkeypatch):
    import cimba.engine.onnx as engine

    monkeypatch.setattr(engine, "_EXTRA_GRAPH_BYTES", len(_linear_source()._model.graph))
    library = engine.load()
    prepare = library.cpy_onnx_prepare
    limits = []

    def observe(address, workers, limit, *args):
        limits.append((workers, limit))
        return prepare(address, workers, limit, *args)

    monkeypatch.setattr(library, "cpy_onnx_prepare", observe)
    shared = _linear_source()
    model = Scalar()
    model.source = cb.sweep(shared, _linear_source(sessions=5), shared, shared)
    study = cb.Experiment(model, replications=1)
    run = study.run(workers=4, on_failure="raise")
    assert (run[model].result == 1.).all()
    assert sorted(limits) == [(4, 1), (4, 2)]

    for workers in (None, 32):
        limits.clear()
        result = study.only(trials=[0], workers=workers, on_failure="raise")
        assert limits == [(1, 1)]
        assert library.cimba_threads_num() == 1
        assert result.meta.workers == workers
        assert result.meta.predictions.requests == 1


def test_centering_before_conversion_preserves_a_split_lost_to_float32():
    # The two observed integers are distinct as doubles. Both have the
    # same float32 representation, before StandardScaler processes them.
    x = np.array([[2**24], [2**24 + 1]], dtype=float)
    estimator = pipeline.make_pipeline(
        preprocessing.StandardScaler(), tree.DecisionTreeRegressor(random_state=7),
    ).fit(x, [3., 9.])
    model = Scalar()
    source = cb.inputs.sklearn(estimator)
    model.source = source
    model.x = cb.sweep(*x[:, 0].tolist())
    actual = cb.Experiment(model).run(workers=2, on_failure="raise")[model].result[:, 0]
    np.testing.assert_array_equal(actual, predict(source, x).ravel())
    assert actual[0] == actual[1]
    np.testing.assert_array_equal(estimator.predict(x), [3., 9.])

    # Subtract the same reference before fitting and before passing the features.
    centered = x - 2**24
    fitted = tree.DecisionTreeRegressor(random_state=7).fit(centered, [3., 9.])
    model.source = cb.inputs.sklearn(fitted)
    model.x = cb.sweep(*centered[:, 0].tolist())
    result = cb.Experiment(model).run(workers=2, on_failure="raise")
    np.testing.assert_array_equal(result[model].result[:, 0], estimator.predict(x))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux OpenMP runtime")
def test_native_prediction_leaves_room_for_another_openmp_runtime():
    # Some packages, including scikit-learn, bundle a private libgomp.
    # Other frameworks load the system copy in the same interpreter.
    library = find_library("gomp")
    if not library:
        pytest.skip("system OpenMP runtime is unavailable")
    model = Scalar()
    model.source = _linear_source()
    CDLL(library)
    assert cb.Experiment(model).run(on_failure="raise")[model].result[0, 0] == 1.


@pytest.mark.parametrize("limit", [1, 2, None])
def test_one_graph_across_runs_worker_counts_and_reused_bindings(limit):
    class Two(cb.Model):
        first: cb.Input[float]
        second: cb.Input[float]
        value: cb.Output[float]

        @cb.process
        def use(self):
            self.value = self.first.predict(1)
            cb.hold(2)
            self.value += self.second.predict(cb.now())

    model = Two()
    model.first = model.second = _linear_source(sessions=limit, record=True)
    study = cb.Experiment(model, replications=31)
    for workers in (1, 5, 2, 7, None):
        result = study.run(workers=workers, on_failure="raise")
        assert (result[model].value == 3).all()
        assert result.meta.predictions.requests == 62
        assert result[model].second.requests(0, 0)[0].features == (2.,)
        assert result[model].second.source[0]["sessions"] == limit
    assert study.only(trials=[3]).meta.predictions.requests == 2


def test_sweep_mixes_graphs_with_and_without_recording():
    model = Scalar()
    x, y = [[0.], [2.]], [0., 4.]
    regressor = linear.LinearRegression().fit(x, y)
    model.source = cb.sweep(cb.inputs.sklearn(regressor, record=True), _linear_source(-1., record=True),
                            cb.inputs.sklearn(tree.DecisionTreeRegressor().fit(x, y)))
    regressor.coef_.fill(0)
    result = cb.Experiment(model, replications=11).run(workers=5, on_failure="raise")
    np.testing.assert_allclose(result[model].result[:, 0], [2., -1., 0.])
    assert result.meta.predictions.requests == 33
    record = result[model].source
    assert record.requests(0, 2)[0].values == pytest.approx((2.,))
    assert record.requests(1, 1)[0].values == (-1.,)
    with pytest.raises(InputError, match="record=True"):
        record.requests(2, 0)


def test_replay_checks_each_request_and_uses_the_whole_recording():
    class Steps(cb.Model):
        source: cb.Input[float]
        steps: cb.Param[int] = 3
        offset: cb.Param[float] = 0.
        total: cb.Output[float] = 0.

        @cb.process
        def read(self):
            for i in range(self.steps):
                self.total += self.source.predict(i + self.offset)
                cb.hold(1)

    model = Steps()
    model.source = _linear_source(record=True)
    recorded = cb.Experiment(model).run(on_failure="raise")[model].source.realization(0, 0)
    assert recorded.describe()["method"] == "prediction.trace"
    assert recorded.describe()["requests"] == 3
    model.source = recorded
    model.steps = cb.sweep(3, 2, 4)
    result = cb.Experiment(model).run()
    assert result.failed[:, 0].tolist() == [False, True, True]
    assert "unused recorded predictions" in result.failure_reasons[1, 0]
    assert "replay exhausted after 3 requests" in result.failure_reasons[2, 0]
    assert result[model].total[0, 0] == 3.
    assert result.meta.predictions.requests == 0
    assert result[model].source.requests(0, 0) == recorded.calls
    model.steps = 3
    model.offset = .5
    changed = cb.Experiment(model).run()
    assert "source: replay mismatch at request 0" in changed.failure_reasons[0, 0]


@pytest.mark.parametrize("vector", [False, True])
def test_legacy_prediction_calls_share_recordings_with_canonical_methods(vector):
    class Reader(cb.Model):
        source: cb.Input[float]
        lags: cb.Array[int] = cb.Array([1, 2])
        row: cb.Array[float] = cb.Array(2)
        legacy: cb.Param[bool]
        answer: cb.Output[float]

        @cb.process
        def read(self):
            if vector:
                if self.legacy:
                    self.source.fill(self.row, self.lags)
                else:
                    self.source.predict_into(self.row, self.lags)
                self.answer = self.row[1]
            elif self.legacy:
                self.answer = self.source.next(self.lags)
            else:
                self.answer = self.source.predict(self.lags)

    model = Reader()
    targets = [[8., 42.]] if vector else [42.]
    fitted = tree.DecisionTreeRegressor().fit([[1., 2.]], targets)
    model.source = cb.inputs.sklearn(fitted, record=True)
    model.legacy = cb.sweep(False, True)
    live = cb.Experiment(model).run(workers=2, on_failure="raise")
    current, old = (live[model].source.realization(i, 0) for i in range(2))
    assert current.log == old.log
    assert old.calls[0].operation == ("predict_into" if vector else "predict")
    assert old.calls[0].features == (1, 2)

    model.source, model.legacy = cb.sweeps([old, current], [False, True])
    replay = cb.Experiment(model).run(workers=2, on_failure="raise")
    assert replay[model].answer[:, 0].tolist() == [42., 42.]
    assert replay.meta.predictions.requests == 0


@pytest.mark.parametrize("probabilities", [False, True])
def test_replay_distinguishes_predict_into_from_predict_proba(probabilities):
    class Score(cb.Model):
        source: cb.Input[float]
        probabilities: cb.Param[bool]
        row: cb.Array[float] = cb.Array(2)
        second: cb.Output[float]

        @cb.process
        def score(self):
            if self.probabilities:
                self.source.predict_proba(self.row, 1.0)
            else:
                self.source.predict_into(self.row, 1.0)
            self.second = self.row[1]

    model = Score()
    if probabilities:
        fitted = tree.DecisionTreeClassifier().fit([[0.], [1.]], [0, 1])
    else:
        fitted = tree.DecisionTreeRegressor().fit([[1.]], [[8., 42.]])
    model.source = cb.inputs.sklearn(fitted, record=True)
    model.probabilities = probabilities
    live = cb.Experiment(model).run(on_failure="raise")
    trace = live[model].source.realization(0, 0)
    assert trace.calls[0].operation == ("predict_proba" if probabilities else "predict_into")
    assert live[model].second[0, 0] == (1.0 if probabilities else 42.0)

    model.source = trace
    model.probabilities = cb.sweep(probabilities, not probabilities)
    replay = cb.Experiment(model).run(workers=2)
    assert replay.failed[:, 0].tolist() == [False, True]
    assert replay[model].second[0, 0] == live[model].second[0, 0]
    assert "replay mismatch at request 0" in replay.failure_reasons[1, 0]
    assert replay[model].source.consumed[:, 0].tolist() == [2, 0]
    assert replay.meta.predictions.requests == 0


def test_decoder_rejects_invalid_prediction_recordings():
    from cimba.engine.abi import PREDICTION
    from cimba.inputs.predictions import decode

    model = Scalar()
    model.source = _linear_source(record=True)
    record = cb.Experiment(model).run(on_failure="raise")[model].source
    log = record.realization(0, 0).log
    first_type = PREDICTION.itemsize + np.dtype(np.float64).itemsize
    corrupt = bytearray(log)
    corrupt[first_type] = ord("s")
    for data in (log[:1], log[:-1], bytes(corrupt)):
        with pytest.raises(InputError, match="prediction"):
            decode(data)
    for field, value in (("probabilities", 1), ("probabilities", 2), ("output_element", 0)):
        corrupt = bytearray(log)
        np.frombuffer(corrupt, PREDICTION, count=1)[field] = value
        with pytest.raises(InputError, match="invalid prediction"):
            decode(bytes(corrupt))


def test_wide_predictions_retry_without_duplicate_records(monkeypatch):
    from cimba.experiments import collect

    copied = []

    def observe(logs):
        copied.extend(logs["count"].tolist())
        return engine_runtime.prediction_bytes(logs)

    monkeypatch.setattr(collect, "prediction_bytes", observe)

    class Planning(cb.Model):
        forecast: cb.Input[float]
        path: cb.Array[float] = cb.Array(45)
        demand: cb.Input[int]
        total: cb.Output[float] = 0.

        @cb.process
        def read(self):
            for i in range(5):
                self.forecast.predict_into(self.path, i)
                self.total += self.path[44] + self.demand.next()

    model = Planning()
    y = np.arange(45.)
    model.forecast = cb.inputs.sklearn(linear.LinearRegression().fit([[0], [1]], [y, y + 1]), record=True)
    model.demand = cb.inputs.row_source("ones", [1], lambda rng, length: np.ones(length),
                                        length_hint=2)
    run = cb.Experiment(model, replications=9).run(workers=3, input_memory=48, on_failure="raise")
    assert run.meta.extensions == 18
    assert copied == [5] * 9  # Only the final attempt of each trial is copied.
    np.testing.assert_allclose(run[model].total, 235.)
    for r in range(9):
        calls = run[model].forecast.requests(0, r)
        assert [c.features for c in calls] == [(i,) for i in range(5)]
        np.testing.assert_allclose(calls[-1].values, y + 4)


def test_spawned_predictions_share_one_ordered_log_and_can_replay():
    class Job(cb.Model):
        work: cb.Input[int]

        @cb.process
        def operate(self):
            self.work.predict(1)
            self.work.predict(2)
            cb.release(self)

    class Fleet(cb.Model):
        work: cb.Input[int]

        @cb.process
        def send(self):
            for _ in range(3):
                cb.spawn(Job, work=self.work)
            self.work.predict(0)

    model = Fleet()
    model.work = cb.inputs.sklearn(tree.DecisionTreeRegressor().fit([[0], [1], [2]], [5, 6, 7]), record=True)
    result = cb.Experiment(model, replications=12).run(workers=4, on_failure="raise")
    assert result.meta.predictions.requests == 12 * 7
    record = result[model].work
    calls = record.requests(0, 0)
    assert {c.spawn for c in calls} == {0, 1, 2, 3}
    assert [c.values for c in calls if c.spawn == 2] == [(6,), (7,)]
    model.work = record.realization(0, 0)
    assert cb.Experiment(model).run(on_failure="raise")[model].work.requests(0, 0) == calls


def test_native_logs_are_released_if_copying_results_fails(monkeypatch):
    from cimba.engine.abi import PREDICTION_LOG
    from cimba.engine.library import load

    model = Scalar()
    model.source = cb.inputs.sklearn(linear.Ridge().fit([[0], [1]], [1., 2.]), record=True)
    study = cb.Experiment(model, replications=17)
    library = load()
    release = library.cpy_prediction_logs_release
    released = []

    def observe(address, count):
        release(address, count)
        data = (ctypes.c_ubyte * (PREDICTION_LOG.itemsize * count)).from_address(address)
        released.append(np.ctypeslib.as_array(data).reshape(count, -1).copy())

    def interrupt(address, size):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(library, "cpy_prediction_logs_release", observe)
        patch.setattr(engine_runtime.ctypes, "string_at", interrupt)
        with pytest.raises(KeyboardInterrupt):
            study.run(workers=4, on_failure="raise")
    logs, = released
    assert len(logs) == 17 and not logs.any()
    result = study.run(workers=3, on_failure="raise")
    assert result.meta.predictions.requests == 17


def test_invalid_calls_fail_the_affected_trial_only():
    class Request(cb.Model):
        source: cb.Input[float]
        mode: cb.Param[int]
        answer: cb.Output[float] = 0.0
        path: cb.Array[float] = cb.Array(2)

        @cb.process
        def read(self):
            self.answer = self.source.predict(1)
            if self.mode == 1:
                self.source.next()
            elif self.mode == 2:
                self.source.predict(1, 2)
            elif self.mode == 3:
                self.source.predict_into(self.path, 1)
            elif self.mode == 4:
                self.source.predict(np.nan)
            elif self.mode == 5:
                self.source.predict(1e40)

    model = Request()
    model.source = cb.inputs.sklearn(tree.DecisionTreeRegressor().fit([[0], [1]], [3., 4.]), record=True)
    model.mode = cb.sweep(*range(6))
    result = cb.Experiment(model, replications=4).run(workers=3)
    assert result.failed[:, 0].tolist() == [False, True, True, True, True, True]
    for i, reason in enumerate(("expected 1 feature, received 0. Use predict(*features)",
                                "expected 1 feature, received 2",
                                "expected array length 1", "NaN at feature 0", "float32 range"), 1):
        assert reason in result.failure_reasons[i, 0]
        assert "source" in result.failure_reasons[i, 0]
        assert len(result[model].source.requests(i, 0)) == 1
    assert (result[model].source.consumed == 1).all()
    assert result.meta.predictions.requests == 24


def test_sequence_fill_on_predictors_suggests_the_matching_prediction_call():
    class Reader(cb.Model):
        source: cb.Input[float]
        row: cb.Array[float] = cb.Array(2)

        @cb.process
        def read(self):
            self.source.fill(self.row)

    model = Reader()
    regressor = tree.DecisionTreeRegressor().fit([[1.]], [[8., 42.]])
    classifier = tree.DecisionTreeClassifier().fit([[0.], [1.]], [0, 1])
    model.source = cb.sweep(
        cb.inputs.sklearn(regressor, metadata={"features": ["age"]}),
        cb.inputs.sklearn(classifier),
    )
    result = cb.Experiment(model).run(workers=2)
    assert "Use predict_into(array, *features). Training order: age" in result.failure_reasons[0, 0]
    assert "Use predict_proba(array, *features)" in result.failure_reasons[1, 0]
    assert not result[model].source.consumed.any()
    assert result.meta.predictions.requests == 0


def test_wrong_operation_and_non_finite_scores():
    model = Scalar()
    model.source = cb.sweep(cb.inputs.sklearn(linear.Ridge().fit([[0], [1]], [[0., 1.], [1., 2.]])),
                            _native_source(unary("Sqrt")))
    model.x = -1.
    result = cb.Experiment(model).run()
    assert "predict requires one value, got 2. Use predict_into(array, *features)" in result.failure_reasons[0, 0]
    assert "non-finite prediction" in result.failure_reasons[1, 0]


def test_integer_conversion_checks_scalar_and_vector_predictions_before_recording():
    class Counts(cb.Model):
        source: cb.Input[int]
        entry: cb.Array[int] = cb.Array(1)
        vector: cb.Param[bool] = False
        answer: cb.Output[int] = 0

        @cb.process
        def read(self):
            if self.vector:
                self.source.predict_into(self.entry, 1)
                self.answer = self.entry[0]
            else:
                self.answer = self.source.predict(1)

    model = Counts()
    model.vector = cb.sweep(True, False)
    model.source = cb.inputs.sklearn(tree.DecisionTreeRegressor().fit([[1]], [2**63]), record=True)
    out = cb.Experiment(model).run()
    assert all("outside integer range" in reason for reason in out.failure_reasons[:, 0])
    assert all(out[model].source.requests(i, 0) == () for i in range(2))
    model.source = cb.inputs.sklearn(tree.DecisionTreeRegressor().fit([[1]], [2.5]), record=True)
    out = cb.Experiment(model).run(on_failure="raise")
    assert (out[model].answer == 2).all()
    assert out[model].source.requests(0, 0)[0].values == (2.5,)


def test_boolean_inputs_convert_scalar_and_vector_outputs_after_recording():
    class Flags(cb.Model):
        any_flag: cb.Input[bool]
        flags: cb.Input[bool]
        row: cb.Array[bool] = cb.Array(3)
        total: cb.Output[int]

        @cb.process
        def read(self):
            self.flags.predict_into(self.row, 0, -0.5, 2)
            self.total = self.any_flag.predict(self.row) + self.row[0] + self.row[1] + self.row[2]

    h, t = graph.helper, graph.TensorProto
    inputs = [h.make_tensor_value_info("x", t.DOUBLE, [3])]
    outputs = [h.make_tensor_value_info("total", t.DOUBLE, [])]
    reduce = h.make_node("ReduceSum", ["x"], ["total"], keepdims=0)
    model = Flags()
    model.any_flag = _native_source(h.make_model(
        h.make_graph([reduce], "total", inputs, outputs),
        opset_imports=[h.make_opsetid("", 18)], ir_version=8), record=True)
    model.flags = _native_source(unary(shape=(3,)), record=True)
    run = cb.Experiment(model, replications=4).run(workers=2, on_failure="raise")
    assert (run[model].total == 3).all()
    assert run[model].flags.requests(0, 0)[0].values == (0., -0.5, 2.)
    call, = run[model].any_flag.requests(0, 0)
    assert call.features == (False, True, True)
    assert call.values == (2.,)


def test_native_runtime_validates_the_selected_tensor():
    graph_model = unary()
    graph_model.graph.node.append(graph.helper.make_node("Neg", ["x"], ["negative"]))
    graph_model.graph.output.append(
        graph.helper.make_tensor_value_info("negative", graph.TensorProto.DOUBLE, [None, 1]))
    with pytest.raises(InputError, match="expected one prediction output"):
        _native_source(graph_model)
    with pytest.raises(InputError, match="unknown model output"):
        _native_source(graph_model, output="missing")
    model = Scalar()
    model.source = _native_source(graph_model, output="negative")
    assert cb.Experiment(model).run(on_failure="raise")[model].result[0, 0] == -1.


def test_classifier_selects_probabilities_automatically():
    class Risk(cb.Model):
        classifier: cb.Input[float]
        probabilities: cb.Array[float] = cb.Array(2)
        late: cb.Output[float]

        @cb.process
        def score(self):
            self.classifier.predict_proba(self.probabilities, .5, 2, True)
            self.late = self.probabilities[1]

    x, y = training()
    fitted = linear.LogisticRegression().fit(x, np.where(y > 0, "late", "early"))
    source = cb.inputs.sklearn(fitted, method="predict_proba", record=True)
    model = Risk()
    model.classifier = source
    result = cb.Experiment(model, replications=10).run(workers=3, on_failure="raise")
    expected = fitted.predict_proba([[.5, 2, 1]])[0]
    np.testing.assert_allclose(result[model].classifier.prefix(0, 0), expected, atol=1e-6)
    np.testing.assert_allclose(result[model].late, expected[1], atol=1e-6)
    converted, = result[model].classifier.source
    assert converted["metadata"]["classes"] == ("early", "late")
    assert converted["method"] == "sklearn"


def test_classifier_provenance_keeps_training_order_and_respects_display_labels():
    pd = pytest.importorskip("pandas")
    x, y = training()
    names = ("distance", "departure_time", "backlog")
    fitted = pipeline.make_pipeline(preprocessing.StandardScaler(), linear.LogisticRegression())
    fitted.fit(pd.DataFrame(x, columns=names), np.where(y > 0, "late", "on_time"))
    metadata = {"version": [1]}
    source = cb.inputs.sklearn(fitted, metadata=metadata)
    display = cb.inputs.sklearn(fitted, metadata={"classes": ("late", "on time"),
                                                  "features": ("km", "time", "jobs")})
    assert metadata == {"version": [1]}
    metadata["version"].append(2)
    fitted.feature_names_in_[0] = "changed"
    fitted.classes_[0] = "changed"
    assert source.describe()["metadata"] == {
        "version": [1], "features": names, "classes": ("late", "on_time")}
    assert display.describe()["metadata"] == {
        "features": ("km", "time", "jobs"), "classes": ("late", "on time")}


def test_sklearn_rejects_unsupported_methods_and_unfitted_models():
    x, y = training()
    with pytest.raises(InputError, match="fitted estimator"):
        cb.inputs.sklearn(linear.LinearRegression())
    with pytest.raises(InputError, match="predict_proba"):
        cb.inputs.sklearn(linear.LogisticRegression().fit(x, y > 0), method="predict")
    with pytest.raises(InputError, match="classifier"):
        cb.inputs.sklearn(linear.LinearRegression().fit(x, y), method="predict_proba")
    with pytest.raises(InputError, match="predict_proba"):
        cb.inputs.sklearn(svm.LinearSVC().fit(x, y > 0), method="predict_proba")
    with pytest.raises(InputError, match="method"):
        cb.inputs.sklearn(linear.LinearRegression().fit(x, y), method="transform")


def test_sklearn_preserves_converter_diagnostics(monkeypatch):
    def unsupported(*args, **kwargs):
        raise RuntimeError("no converter for an estimator step")

    monkeypatch.setattr(converter, "to_onnx", unsupported)
    with pytest.raises(InputError, match="inputs.sklearn.*Ridge.*pipeline steps") as caught:
        cb.inputs.sklearn(linear.Ridge().fit(*training()))
    assert "no converter" in str(caught.value.__cause__)


def test_sklearn_validates_options_before_converting(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid options should fail before conversion")

    monkeypatch.setattr(converter, "to_onnx", unexpected)
    fitted = linear.LinearRegression().fit(*training())
    with pytest.raises(InputError, match="record"):
        cb.inputs.sklearn(fitted, record=1)
    with pytest.raises(InputError, match="metadata"):
        cb.inputs.sklearn(fitted, metadata=[])
    for bad in (0, -1, 1.5, True):
        with pytest.raises(InputError, match="sessions"):
            cb.inputs.sklearn(fitted, sessions=bad)


def test_native_runtime_validates_converted_signatures():
    with pytest.raises(InputError, match="empty model"):
        _native_source(graph.ModelProto())
    with pytest.raises(InputError, match="inputs.sklearn"):
        _native_source(unary("UnknownTestOperator"))
    for name in ("", "x\0y"):
        with pytest.raises(InputError, match="output"):
            _native_source(unary(), output=name)
    for shape in ((2, 1), (None, None), (1, 1, 1), ()):
        with pytest.raises(InputError, match="row|feature count"):
            _native_source(unary(shape=shape))
    with pytest.raises(InputError, match="float32 or float64"):
        _native_source(unary(dtype=graph.TensorProto.INT64))
    model = unary()
    model.graph.input.append(graph.helper.make_tensor_value_info("second", graph.TensorProto.FLOAT, [1]))
    with pytest.raises(InputError, match="one feature tensor"):
        _native_source(model)
    matrix = unary(shape=(4,))
    shape = graph.helper.make_tensor("shape", graph.TensorProto.INT64, [2], [2, 2])
    matrix.graph.initializer.append(shape)
    matrix.graph.node[0].op_type = "Reshape"
    matrix.graph.node[0].input.append("shape")
    matrix.graph.output[0].CopyFrom(
        graph.helper.make_tensor_value_info("y", graph.TensorProto.DOUBLE, [2, 2]))
    with pytest.raises(InputError, match="prediction vector"):
        _native_source(matrix)


def test_worker_count_checked_before_reserving_inference_buffers():
    model = Scalar()
    model.source = _linear_source()
    for bad in (0, -1, 2**32):
        with pytest.raises(ValueError, match="workers must be positive"):
            cb.Experiment(model).run(workers=bad)


def test_runtime_error_keeps_other_trials_and_the_next_run_usable():
    helper = graph.helper
    t = graph.TensorProto
    nodes = [helper.make_node("Cast", ["x"], ["index"], to=t.INT64),
             helper.make_node("Gather", ["values", "index"], ["y"])]
    inputs = [helper.make_tensor_value_info("x", t.DOUBLE, [1])]
    outputs = [helper.make_tensor_value_info("y", t.DOUBLE, [1])]
    values = helper.make_tensor("values", t.DOUBLE, [2], [14., 19.])
    model = Scalar()
    model.source = _native_source(helper.make_model(
        helper.make_graph(nodes, "lookup", inputs, outputs, [values]),
        opset_imports=[helper.make_opsetid("", 18)], ir_version=8), record=True)
    model.x = cb.sweep(0., 2., 1.)
    study = cb.Experiment(model)
    for _ in range(2):
        run = study.run(workers=1)
        assert run.failed[:, 0].tolist() == [False, True, False]
        assert "source" in run.failure_reasons[1, 0]
        assert "Gather" in run.failure_reasons[1, 0]
        assert run[model].source.requests(1, 0) == ()
        assert run.meta.predictions.requests == 2
        np.testing.assert_array_equal(run[model].result[:, 0], [14., np.nan, 19.])


def test_sklearn_source_requires_an_input_field():
    class Model(cb.Model):
        demand: cb.Series[float] = cb.Series(step=1)

    m = Model()
    m.demand = cb.inputs.sklearn(linear.LinearRegression().fit(*training()))
    with pytest.raises(ModelDefinitionError, match="predicted sources require cb.Input"):
        cb.Experiment(m).run()


class Lagged(cb.Model):
    forecast: cb.Input[float]
    orders: cb.Input[int] = cb.inputs.dist.dice(low=1, high=5)
    lags: cb.Array[float] = cb.Array(2)
    flags: cb.Array[bool] = cb.Array(1)
    packed: cb.Output[float] = 0.0
    scalar: cb.Output[float] = 0.0

    @cb.process
    def update(self):
        for i in range(6):
            orders = self.orders.next()
            self.flags[0] = i % 2 == 0
            # A cb.Array passes its elements in order, like separate scalars.
            self.packed += self.forecast.predict(self.lags, orders - 3, self.flags)
            self.scalar += self.forecast.predict(self.lags[0], self.lags[1], orders - 3, self.flags[0])
            self.lags[1] = self.lags[0]
            self.lags[0] = orders
            cb.hold(1)


def test_array_features_match_scalar_features_and_replay():
    rows = np.random.default_rng(3).uniform(-2, 2, (80, 4))
    estimator = linear.LinearRegression().fit(rows, rows @ [.5, -.25, 1, 2])
    model = Lagged()
    source = cb.inputs.sklearn(estimator, record=True)
    model.forecast = source
    result = cb.Experiment(model, replications=6).run(workers=3, on_failure="raise")
    np.testing.assert_array_equal(result[model].packed, result[model].scalar)
    calls = result[model].forecast.requests(0, 0)
    assert [c.features for c in calls[0::2]] == [c.features for c in calls[1::2]]
    assert all(type(c.features[3]) is bool for c in calls)
    expected = predict(source, [c.features for c in calls]).ravel()
    np.testing.assert_allclose(result[model].forecast.prefix(0, 0), expected, atol=1e-12)
    model.forecast = result[model].forecast.realization(0, 0)
    replayed = cb.Experiment(model).run(on_failure="raise")
    assert replayed[model].forecast.requests(0, 0) == calls


def test_wide_and_empty_array_features():
    class Wide(cb.Model):
        forecast: cb.Input[float]
        row: cb.Array[float] = cb.Array(5000)
        empty: cb.Array[int] = cb.Array(0)
        value: cb.Output[float] = 0.0

        @cb.process
        def update(self):
            for i in range(5000):
                self.row[i] = i
            self.value = self.forecast.predict(self.empty, self.row, self.empty)

    h, t = graph.helper, graph.TensorProto
    total = h.make_model(h.make_graph(
        [h.make_node("ReduceSum", ["x"], ["y"], keepdims=1)], "sum",
        [h.make_tensor_value_info("x", t.DOUBLE, [None, 5000])],
        [h.make_tensor_value_info("y", t.DOUBLE, [None, 1])]),
        opset_imports=[h.make_opsetid("", 18)], ir_version=8)
    wide = Wide()
    wide.forecast = _native_source(total)
    result = cb.Experiment(wide, replications=4).run(workers=2, on_failure="raise")
    assert (result[wide].value == 4999 * 5000 / 2).all()


def test_runtime_library_can_be_chosen_explicitly(monkeypatch, tmp_path):
    from cimba.engine import onnx as engine

    found = engine._runtime()
    try:
        monkeypatch.setenv(engine.LIBRARY_VARIABLE, found._name)
        engine._runtime.cache_clear()
        assert engine._runtime()._name == found._name
        assert _linear_source().describe()["features"] == 1
        monkeypatch.setenv(engine.LIBRARY_VARIABLE, str(tmp_path / "missing.so"))
        engine._runtime.cache_clear()
        with pytest.raises(ImportError, match=engine.LIBRARY_VARIABLE):
            engine._runtime()
    finally:
        monkeypatch.delenv(engine.LIBRARY_VARIABLE, raising=False)
        engine._runtime.cache_clear()


def test_in_place_predict_into_records_original_features_and_replays_scalar_arguments():
    class Lags(cb.Model):
        forecast: cb.Input[float]
        row: cb.Array[float] = cb.Array([1.5, -2.0, 3.25])
        separate: cb.Param[bool] = False
        total: cb.Output[float]

        @cb.process
        def read(self):
            if self.separate:
                self.forecast.predict_into(self.row, self.row[0], self.row[1], self.row[2])
            else:
                self.forecast.predict_into(self.row, self.row)
            self.total = self.row[0] + self.row[1] + self.row[2]

    model = Lags()
    model.forecast = _native_source(unary("Neg", shape=(1, 3)), record=True)
    record = cb.Experiment(model).run(on_failure="raise")[model].forecast
    call, = record.requests(0, 0)
    assert call.features == (1.5, -2.0, 3.25)
    assert call.values == (-1.5, 2.0, -3.25)
    model.forecast = record.realization(0, 0)
    model.separate = True
    again = cb.Experiment(model).run(on_failure="raise")
    assert again[model].total[0, 0] == -2.75
    assert again[model].forecast.requests(0, 0) == (call,)


def test_replay_preserves_feature_types_and_large_integers_before_float_conversion():
    class ReviewRow(cb.Model):
        graph: cb.Input[float]
        ids: cb.Array[int] = cb.Array([2**53 + 1, -3])
        flags: cb.Array[bool] = cb.Array([True, False])
        change: cb.Param[int] = 0
        total: cb.Output[float]

        @cb.process
        def read(self):
            if self.change == 1:
                self.ids[0] -= 1  # Same float64 value, different integer.
            if self.change == 2:
                self.total = self.graph.predict(self.ids, 1, 0, np.uint64(2**63 + 4))
            else:
                self.total = self.graph.predict(self.ids, self.flags, np.uint64(2**63 + 4))

    model = ReviewRow()
    estimator = linear.LinearRegression().fit(np.zeros((2, 5)), [5., 5.])
    model.graph = cb.inputs.sklearn(estimator, record=True)
    trace = cb.Experiment(model).run(on_failure="raise")[model].graph.realization(0, 0)
    call, = trace.calls
    assert call.features == (2**53 + 1, -3, True, False, 2**63 + 4)
    assert tuple(map(type, call.features)) == (int, int, bool, bool, int)
    model.graph = trace
    model.change = cb.sweep(0, 1, 2)
    result = cb.Experiment(model).run(workers=2)
    assert result.failed[:, 0].tolist() == [False, True, True]
    assert all("replay mismatch" in error for error in result.failure_reasons[1:, 0])


def test_released_feature_array_fails_only_the_affected_trial():
    class Lags(cb.Model):
        row: cb.Array[float] = cb.Array([3.0])

    class Reader(cb.Model):
        graph: cb.Input[float]
        release: cb.Param[bool]
        output: cb.Output[float]

        @cb.process
        def read(self):
            child = cb.spawn(Lags)
            features = child.row
            if self.release:
                cb.release(child)
            self.output = self.graph.predict(features)

    model = Reader()
    model.graph = _linear_source(record=True)
    model.release = cb.sweep(True, False)
    result = cb.Experiment(model).run(workers=1)
    assert result.failed[:, 0].tolist() == [True, False]
    assert "graph:" in result.failure_reasons[0, 0] and "released" in result.failure_reasons[0, 0]
    assert result[model].graph.requests(0, 0) == ()
    assert result[model].output[1, 0] == 3.


def test_mixed_sweep_counts_only_graph_evaluations_across_retries():
    class Plan(cb.Model):
        source: cb.Input[float]
        demand: cb.Input[float]
        predict: cb.Param[bool] = True
        cost: cb.Output[float] = 0.

        @cb.process
        def read(self):
            for i in range(3):
                if self.predict:
                    self.cost += self.source.predict(i)
                else:
                    self.cost += self.source.next()
                self.cost += self.demand.next()

    model = Plan()
    model.demand = cb.inputs.trace([1.] * 3)
    model.source = _linear_source(record=True)
    trace = cb.Experiment(model).run(on_failure="raise")[model].source.realization(0, 0)
    model.source, model.predict = cb.sweeps(
        [model.source, cb.inputs.dist.normal(), trace], [True, False, True])
    model.demand = cb.inputs.row_source("ones", [1], lambda rng, length: np.ones(length),
                                        length_hint=2)
    run = cb.Experiment(model, replications=4).run(workers=2, input_memory=48, on_failure="raise")
    assert run.meta.extensions == 12
    assert run.meta.predictions.requests == 4 * (3 + 3)
    assert (run[model].cost[[0, 2]] == 6).all()
    for rep in range(4):
        assert run[model].source.requests(0, rep) == run[model].source.requests(2, rep) == trace.calls
        assert len(run[model].source.prefix(1, rep)) == 3


@pytest.mark.parametrize("kind", ["estimator", "pipeline", "booster"])
@pytest.mark.parametrize("classes", [0, 2, 3])
def test_lightgbm_predictions_in_native_workers(kind, classes):
    lgb = pytest.importorskip("lightgbm")
    x, y = training()
    estimator = lgb.LGBMClassifier if classes else lgb.LGBMRegressor
    fitted = estimator(n_estimators=8, num_leaves=5, n_jobs=1, verbosity=-1)
    if kind == "pipeline":
        fitted = pipeline.make_pipeline(preprocessing.StandardScaler(), fitted)
    target = np.arange(len(y)) % classes if classes else y
    fitted.fit(x, target)
    predictor = fitted.booster_ if kind == "booster" else fitted
    method = "predict_proba" if classes else "predict"
    source = cb.inputs.sklearn(predictor, record=True)
    assert source.describe()["method"] == "sklearn"

    class Score(cb.Model):
        prediction: cb.Input[float]
        probabilities: cb.Array[float] = cb.Array(classes or 1)
        result: cb.Output[float]

        @cb.process
        def read(self):
            for i in range(5):
                if classes:
                    self.prediction.predict_proba(self.probabilities, i / 5.0, -1, True)
                    self.result = self.probabilities[1]
                else:
                    self.result = self.prediction.predict(i / 5.0, -1, True)

    model = Score()
    model.prediction = source
    runs = cb.Experiment(model, replications=6).run(workers=3, on_failure="raise")[model]
    rows = np.array([[i / 5.0, -1, 1] for i in range(5)])
    expected = getattr(fitted, method)(rows).reshape(5, -1)
    for r in range(6):
        actual = [call.values for call in runs.prediction.requests(0, r)]
        np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_predict_uses_current_state_and_replays_class_default():
    fitted = linear.LinearRegression().fit([[0], [1]], [2, 5])

    class Warehouse(cb.Model):
        duration: cb.Input[float] = cb.inputs.sklearn(fitted, record=True)
        total: cb.Output[float] = 0.0

        @cb.process
        def dispatch(self):
            self.total = self.duration.predict(cb.now())
            cb.hold(self.total)
            self.total += self.duration.predict(cb.now())

    model = Warehouse()
    run = cb.Experiment(model, replications=4).run(workers=2, on_failure="raise")
    np.testing.assert_allclose(run[model].total, 10.0)
    recorded = run[model].duration
    assert [r.features for r in recorded.requests(0, 0)] == [(0.0,), (2.0,)]
    assert all(r.operation == "predict" for r in recorded.requests(0, 0))
    model.duration = recorded.realization(0, 0)
    replay = cb.Experiment(model).run(on_failure="raise")
    assert replay.meta.predictions.requests == 0
    np.testing.assert_allclose(replay[model].total, 10.0)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("dtype", [int, bool])
def test_classifier_vector_rejects_lossy_storage_live_and_on_replay(dtype, legacy):
    def reader(element):
        class Reader(cb.Model):
            source: cb.Input[element]
            row: cb.Array[element] = cb.Array(2)

            @cb.process
            def read(self):
                if legacy:
                    self.source.fill(self.row, 1.0)
                else:
                    self.source.predict_into(self.row, 1.0)

        return Reader()

    fitted = linear.LogisticRegression().fit([[0.], [1.], [2.], [3.]], [0, 0, 1, 1])
    model = reader(float)
    model.source = cb.inputs.sklearn(fitted, record=True)
    trace = cb.Experiment(model).run(on_failure="raise")[model].source.realization(0, 0)
    assert trace.calls[0].operation == "predict_into"
    np.testing.assert_allclose(trace.calls[0].values, fitted.predict_proba([[1.]])[0], atol=1e-6)

    other = reader(dtype)
    regression = tree.DecisionTreeRegressor().fit([[1.]], [[0., 1.]])
    other.source = cb.sweep(model.source, trace, cb.inputs.sklearn(regression))
    out = cb.Experiment(other).run(workers=2)
    assert out.failed[:, 0].tolist() == [True, True, False]
    assert "class probabilities require" in out.failure_reasons[0, 0]
    assert "replay mismatch at request 0" in out.failure_reasons[1, 0]
    assert out[other].source.consumed[:, 0].tolist() == [0, 0, 2]
    assert out.meta.predictions.requests == 1


def test_feature_diagnostics_use_training_order_and_flatten_arrays():
    class Warehouse(cb.Model):
        duration: cb.Input[float]
        mode: cb.Param[int] = 0
        row: cb.Array[float] = cb.Array([12., 13.])

        @cb.process
        def dispatch(self):
            if self.mode == 0:
                self.duration.predict(self.row)
            elif self.mode == 1:
                self.duration.predict(self.row, self.row, 7)
            elif self.mode == 2:
                self.row[1] = np.nan
                self.duration.predict(1, self.row)
            else:
                self.duration.predict(self.row, np.inf)

    pd = pytest.importorskip("pandas")
    x, y = training()
    names = ["distance", "departure_time", "backlog"]
    fitted = linear.Ridge().fit(pd.DataFrame(x, columns=names), y)
    model = Warehouse()
    model.duration = cb.inputs.sklearn(fitted)
    fitted.feature_names_in_[0] = "changed"
    model.mode = cb.sweep(0, 1, 2, 3)
    result = cb.Experiment(model, replications=4).run(workers=3)
    assert result[model].duration.source[0]["metadata"] == {"features": tuple(names)}
    assert result.failed.all()
    for message in result.failure_reasons.ravel():
        assert "warehouse.duration:" in message
    for i, count in enumerate([2, 5]):
        assert f"expected 3 features, received {count}" in result.failure_reasons[i, 0]
        assert "distance, departure_time, backlog" in result.failure_reasons[i, 0]
    assert "NaN at feature 2 (backlog)" in result.failure_reasons[2, 0]
    assert "+Inf at feature 2 (backlog)" in result.failure_reasons[3, 0]


def test_prediction_method_and_output_errors_follow_the_bound_estimator():
    class Warehouse(cb.Model):
        risk: cb.Input[float]
        scalar: cb.Param[bool] = False
        probabilities: cb.Array[float] = cb.Array(2)

        @cb.process
        def predict_risk(self):
            if self.scalar:
                self.risk.predict(1)
            else:
                self.risk.predict_proba(self.probabilities, 1)

    model = Warehouse()
    x = [[0.], [1.], [2.]]
    y = [0, 1, 2]
    classifier = cb.inputs.sklearn(tree.DecisionTreeClassifier().fit(x, y))
    regressor = cb.inputs.sklearn(linear.Ridge().fit(x, y))
    model.risk = cb.sweep(classifier, regressor)
    model.scalar = cb.sweep(True, False)
    result = cb.Experiment(model, replications=3).run(workers=2)
    assert result.failed.sum() == 9
    errors = result.failure_reasons[result.failed]
    for reason in ("classifier requires predict_proba", "regressor requires predict(",
                   "expected array length 3 for class probabilities, received 2"):
        assert sum(f"warehouse.risk: {reason}" in message for message in errors) == 3


def test_sklearn_diagnostics_use_only_matching_feature_labels():
    model = Scalar()
    labels = ["distance", "departure"]
    fitted = linear.Ridge().fit([[0., 1.], [2., 3.]], [4., 5.])
    named = cb.inputs.sklearn(fitted, metadata={"features": labels})
    labels[0] = "changed"
    model.source = cb.sweep(named, cb.inputs.sklearn(fitted, metadata={"features": ["only"]}))
    result = cb.Experiment(model, replications=2).run(workers=2)
    assert result.failed.all()
    assert "expected 2 features, received 1. Training order: distance, departure" in result.failure_reasons[0, 0]
    assert result.failure_reasons[1, 0].endswith("expected 2 features, received 1")
