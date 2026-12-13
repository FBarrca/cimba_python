"""Public external generators and their integration with experiment planning."""

import numpy as np
import pytest

import cimba as cb
from cimba import inputs
from cimba.experiments import ExperimentConfigError
from cimba.schema import ModelDefinitionError


class Market(cb.Model):
    north: cb.Series[float] = cb.Series(step=1.0)
    south: cb.Series[float] = cb.Series(step=1.0)
    price: cb.Param[float] = 1.0
    income: cb.Output[float] = 0.0

    @cb.process
    def open(self):
        for day in range(7):
            self.income += self.price * (self.north.now() + self.south.now())
            cb.hold(1.0)


class Regions:
    def __init__(self):
        self.lengths = []

    def generate(self, rng, length):
        self.lengths.append(length)
        x = rng.integers(10, 99, size=length)
        return np.column_stack((x, x + 100))


class Batches(Regions):
    def __init__(self):
        super().__init__()
        self.batches = []

    def generate_batch(self, rngs, length):
        self.batches.append(len(rngs))
        return np.stack([self.generate(rng, length) for rng in rngs])


class BatchOnly:
    def generate_batch(self, rngs, length):
        return np.stack([rng.random(length) for rng in rngs])


def market(generator, **kwargs):
    m = Market()
    m.price = cb.sweep(1.0, 2.0)
    areas = inputs.generated(generator, columns=("north", "south"), **kwargs)
    m.north = areas["north"]
    m.south = areas["south"]
    return m, cb.Experiment(m, window=cb.Window(duration=7.0), replications=6,
                            seeds=np.array([42, 42, 3, 10, 9, 7]))


@pytest.mark.parametrize("record", [False, True])
def test_one_joint_draw_per_seed_and_batching_across_replicates(record):
    single = Regions()
    assert isinstance(single, inputs.ScenarioGenerator)
    m, experiment = market(single, record=record)
    expected = experiment.run(workers=1, on_failure="raise")[m]
    assert single.lengths == [7] * 5
    assert experiment.snapshot._row_bytes == 5 * 2 * 7 * 8

    batch = Batches()
    assert isinstance(batch, inputs.BatchScenarioGenerator)
    n, experiment = market(batch, record=record)
    budget = 2 * 2 * 7 * 8
    with pytest.raises(ExperimentConfigError, match="one replication"):
        experiment.run(input_memory=111)
    result = experiment.run(workers=4, input_memory=budget, on_failure="raise")
    assert result.meta.compile.misses == 0
    assert result.meta.chunks == 3
    assert experiment.snapshot._row_bytes <= budget
    assert batch.batches == [2, 2, 1]
    out = result[n]
    np.testing.assert_array_equal(out.income, expected.income)
    np.testing.assert_array_equal(out.income[1], 2 * out.income[0])
    for rep in range(6):
        x = out.north.prefix(0, rep)
        y = out.south.prefix(1, rep)
        assert not x.flags.writeable
        np.testing.assert_array_equal(x + 100, y)
        assert out.income[0, rep] == (x + y).sum()
    assert out.north.source[0]["stream"] == out.south.source[0]["stream"]
    assert out.north.source[0]["column"] == "north"
    assert out.north.source[0] is out.north.source[1]
    assert out.south.source[0] is out.south.source[1]
    if record:
        assert batch.batches == [2, 2, 1]
    # The focused design reindexes points and preserves duplicate coordinates.
    focused = experiment.only(trials=[7, 5, 7], workers=1, input_memory=budget)[n]
    np.testing.assert_array_equal(focused.income[:, 0], out.income[[1, 0, 1], [1, 5, 1]])
    np.testing.assert_array_equal(focused.south.prefix(2, 0), out.south.prefix(1, 1))


class Reader(cb.Model):
    source: cb.Input[float]
    count: cb.Param[int] = 5
    total: cb.Output[float] = 0.0

    @cb.process
    def read(self):
        for i in range(self.count):
            self.total += self.source.next()


class VaryByLength:
    def __init__(self):
        self.offset = 0

    def generate(self, rng, length):
        return np.arange(length) + self.offset + length


def test_generated_wrap_replays_original_length_and_optional_recording():
    for record in (True, False):
        generator = VaryByLength()
        m = Reader()
        m.source = inputs.generated(generator, length=2, on_exhausted="wrap", record=record)
        out = cb.Experiment(m, replications=3).run(workers=2)[m]
        if record:
            generator.offset = 100
        assert out.total[0, 0] == 12
        np.testing.assert_array_equal(out.source.prefix(0, 0), [2, 3, 2, 3, 2])
        np.testing.assert_array_equal(out.source.rows(0, 0), [2, 3, 2, 3, 2])
        m.source = out.source.realization(0, 1)
        replay = cb.Experiment(m, seed=92).run(workers=1)
        assert replay[m].total[0, 0] == out.total[0, 1]


def test_batch_only_sweep_and_metadata():
    model = Reader()
    generator = BatchOnly()
    metadata = {"version": "2026", "columns": ["sales"],
                "labels": {"forecast"}, "weights": np.array([0.3, 0.7])}
    scenario = inputs.generated(generator, length=8, metadata=metadata, tag="sales")
    metadata["columns"].append("margin")
    metadata["weights"][0] = 0.1
    model.source = cb.sweep(scenario, inputs.dist.uniform(), inputs.trace([1]*9))
    result = cb.Experiment(model, replications=3).run(workers=2, on_failure="raise")
    out = result[model]
    assert out.source.source[0]["metadata"]["columns"] == ("sales",)
    saved = out.source.source[0]["metadata"]
    assert saved["labels"] == frozenset({"forecast"})
    assert saved["weights"][0] == 0.3
    with pytest.raises(ValueError, match="read-only"):
        saved["weights"][0] = 1.0
    assert out.source.source[0]["stream"] == "sales"
    for point in range(3):
        prefix = out.source.prefix(point, 2)
        assert prefix.shape == (5,)
        assert sum(prefix) == out.total[point, 2]
    assert len(out.source.rows(2, 2)) == 9
    assert out.source.realization(2, 2).values.shape == (5,)


def test_sequential_and_unbounded_generators_require_length():
    m = Reader()
    m.source = inputs.generated(BatchOnly())
    with pytest.raises(ModelDefinitionError, match="length"):
        cb.Experiment(m, window=cb.Window(duration=7))
    m, _ = market(Regions())
    with pytest.raises(ModelDefinitionError, match="length"):
        cb.Experiment(m)


class Cases(cb.Model):
    work: cb.IndexedInput[int] = cb.IndexedInput(size=12)
    total: cb.Output[int] = 0

    @cb.process
    def handle(self):
        self.total = self.work[4] + self.work[0]


def test_indexed_generator_infers_bound_without_losing_length_on_replay():
    m = Cases()
    m.work = inputs.generated(VaryByLength())
    out = cb.Experiment(m).run(workers=1)[m]
    assert out.total[0, 0] == 28
    assert out.work.consumed[0, 0] == 5
    np.testing.assert_array_equal(out.work.prefix(0, 0), np.arange(12, 17))
    m.work = out.work.realization(0, 0)
    assert cb.Experiment(m).run(workers=1)[m].total[0, 0] == 28


@pytest.mark.parametrize("options", [
    {"columns": ()}, {"columns": "north"}, {"columns": ["x", "x"]},
    {"columns": [None]}, {"tag": ""}, {"length": 0}, {"length": 2.5},
    {"on_exhausted": "extend"}, {"length": 6, "max_length": 3},
])
def test_invalid_generator_options(options):
    with pytest.raises(inputs.InputError):
        inputs.generated(Regions(), **options)


@pytest.mark.parametrize("invalid", [
    np.ones((2, 6, 2)), np.ones((1, 7, 2)), np.ones((2, 7, 3)),
    np.full((2, 7, 2), np.inf), np.full((2, 7, 2), "3"),
    np.ones((2, 7, 2), dtype=complex), np.ones((2, 7, 2), dtype=object),
])
def test_invalid_joint_scenario_never_reaches_native_code(invalid):
    class Bad:
        def generate_batch(self, rngs, length):
            return invalid

    _, experiment = market(Bad())
    with pytest.raises(inputs.InputError, match="invalid rows"):
        experiment.run(workers=1, input_memory=224)


class StructuralSource:
    on_exhausted = "extend"
    tag = "external"
    length_hint = 2
    prefix_stable = True
    max_length = 5

    def describe(self):
        return {"version": 1, "method": "test"}

    def generate(self, rngs, length):
        return np.stack([rng.random(length) for rng in rngs])


def test_structural_row_source_binds_extends_and_replays():
    source = StructuralSource()
    assert isinstance(source, inputs.RowSource)
    m = Reader()
    m.source = source
    out = cb.Experiment(m, replications=5).run(workers=3, on_failure="raise")[m]
    for rep in range(5):
        assert out.source.extended[0, rep] == 2
        assert sum(out.source.prefix(0, rep)) == out.total[0, rep]


@pytest.mark.parametrize("length", [None, 2.5, -1, True])
def test_direct_row_generation_checks_length_before_calling_provider(length):
    custom = inputs.row_source("custom", [1], lambda rng, n: rng.random(n))
    for source in (inputs.generated(BatchOnly()), custom):
        with pytest.raises(inputs.InputError, match="length"):
            source.generate([np.random.default_rng(42)], length)


def test_invalid_structural_policy_is_reported_at_the_field():
    m = Reader()
    m.source = StructuralSource()
    m.source.on_exhausted = ["fail"]
    with pytest.raises(ModelDefinitionError, match="reader.source: invalid exhaustion policy"):
        cb.Experiment(m).run()


def test_analysis_samples_external_panel_once_and_preserves_dependence():
    generator = Batches()
    panel = inputs.generated(generator, columns=("north", "south"), length=70)
    ref = {"north": np.arange(30), "south": np.arange(30) + 100}
    with pytest.warns(DeprecationWarning, match="0.13"):
        report = cb.analysis.check_input(panel, reference=ref)
    assert generator.batches == [1]
    assert generator.lengths == [70]
    assert report.keys == ("north", "south")
    assert report.generated_correlation[0, 1] == pytest.approx(1.0)
    with pytest.warns(DeprecationWarning, match="0.13"):
        member = cb.analysis.check_input(panel["north"], reference=ref["north"])
    assert member.generated_mean == report.members[0].generated_mean


def test_sweep_of_recorded_external_source_with_other_sources():
    generator = VaryByLength()
    external = inputs.generated(generator, length=5, record=True)
    m = Reader()
    m.source = cb.sweep(external, inputs.trace([2] * 5), inputs.dist.uniform())
    experiment = cb.Experiment(m, replications=4)
    result = experiment.run(workers=1, input_memory=40)
    generator.offset = 200
    del experiment
    out = result[m]
    for point in range(3):
        for rep in range(4):
            path = out.source.prefix(point, rep)
            assert sum(path) == out.total[point, rep]


def test_extension_of_one_joint_column_uses_correct_stride_and_history():
    class Pair(cb.Model):
        first: cb.Input[float]
        second: cb.Input[float]
        total: cb.Output[float] = 0.0

        @cb.process
        def consume(self):
            self.total = self.first.next()
            for i in range(11):
                self.total += self.second.next()

    model = Pair()
    provider = Regions()
    columns = inputs.generated(provider, columns=("a", "b"), length=2,
                               prefix_stable=True, on_exhausted="extend", record=True)
    model.first, model.second = columns["a"], columns["b"]
    result = cb.Experiment(model, replications=3).run(workers=2, on_failure="raise")
    out = result[model]
    np.testing.assert_array_equal(out.first.extended, 0)
    np.testing.assert_array_equal(out.second.extended, 3)
    for rep in range(3):
        a = out.first.prefix(0, rep)
        b = out.second.prefix(0, rep)
        assert a[0] + 100 == b[0]
        assert out.total[0, rep] == a.sum() + b.sum()


def test_sparse_consumption_and_wrapped_legacy_replay():
    m = Reader()
    for source in (
        inputs.trace([1, 2], on_exhausted="wrap"),
        inputs.row_source("wrap", [1], lambda rng, n: np.arange(1, n+1),
                          max_length=2, length_hint=2, on_exhausted="wrap"),
    ):
        m.source = source
        record = cb.Experiment(m).run(workers=1)[m].source
        np.testing.assert_array_equal(record.prefix(0, 0), [1, 2, 1, 2, 1])
        np.testing.assert_array_equal(record.rows(0, 0),
                                      [1, 2] if isinstance(source, inputs.TraceSource)
                                      else [1, 2, 1, 2, 1])
    m.source = inputs.row_source("dependent", [1], lambda rng, n: np.full(n, n),
                                 length_hint=8, prefix_stable=False, on_exhausted="fail")
    out = cb.Experiment(m).run(workers=1)[m]
    np.testing.assert_array_equal(out.source.prefix(0, 0), [8]*5)
    assert out.total[0, 0] == 40


def test_sparse_series_realization_includes_unread_buckets_and_can_be_rebound():
    class Sparse(cb.Model):
        day: cb.Series[float] = cb.Series(step=2, origin=1)
        total: cb.Output[float]

        @cb.process
        def consume(self):
            self.total = self.day.at(5) + self.day.at(1) + self.day.at(5)

    model = Sparse()
    model.day = inputs.generated(VaryByLength())
    window = cb.Window(warmup=1, duration=12, cooldown=4)
    result = cb.Experiment(model, window=window).run(workers=1)
    record = result[model].day
    assert record.source[0]["initial_length"] == 8
    np.testing.assert_array_equal(record.prefix(0, 0), [8, 9, 10])
    model.day = record.realization(0, 0)
    replay = cb.Experiment(model, window=window).run(workers=1)
    assert replay[model].total[0, 0] == 28


def test_replay_of_zero_reads_is_empty_and_needs_no_generator():
    model = Reader()
    model.count = 0
    generator = VaryByLength()
    model.source = inputs.generated(generator, length=3)
    result = cb.Experiment(model).run(workers=1)[model]
    generator.generate = None
    trace = result.source.realization(0, 0)
    assert not trace.values.size
    model.source = trace
    model.count = cb.sweep(0, 1)
    rerun = cb.Experiment(model).run(workers=1)
    assert rerun.failed[:, 0].tolist() == [False, True]


def test_recorded_rows_are_retained_across_structural_sweeps_and_negative_indices():
    class Root(cb.Model):
        child: Reader

    generator = VaryByLength()
    source = inputs.generated(generator, length=5, record=True, tag="paired")
    left, right = Reader(), Reader()
    left.source = right.source = source
    root = Root()
    root.child = cb.sweep(left, right)
    result = cb.Experiment(root, replications=4).run(workers=1, input_memory=40)
    generator.offset = 100
    np.testing.assert_array_equal(result[left].source.prefix(0, -1), np.arange(5, 10))
    np.testing.assert_array_equal(result[right].source.prefix(-1, -1), np.arange(5, 10))
    with pytest.raises(KeyError, match="not part of design"):
        result[left].source.prefix(1, 0)


def test_different_horizons_of_joint_fields_use_longest_once():
    class Mixed(cb.Model):
        price: cb.Series[float] = cb.Series(step=2)
        quantity: cb.IndexedInput[float] = cb.IndexedInput(size=12)
        income: cb.Output[float]

        @cb.process
        def read(self):
            self.income = self.price.at(0) * self.quantity[11]

    model = Mixed()
    generator = Batches()
    panel = inputs.generated(generator, columns=("price", "qty"), record=True)
    model.price, model.quantity = panel["price"], panel["qty"]
    result = cb.Experiment(model, replications=2, window=cb.Window(duration=6)).run(workers=2)
    assert generator.lengths == [12, 12]
    assert generator.batches == [2]
    out = result[model]
    assert out.income[0, 0] == out.price.prefix(0, 0)[0] * out.quantity.prefix(0, 0)[11]
    assert generator.batches == [2]


def test_extension_limit_does_not_determine_starting_allocation():
    m = Cases()
    m.work = inputs.row_source("bounded", [1], lambda rng, n: np.arange(n),
                               max_length=2**36, on_exhausted="fail")
    out = cb.Experiment(m).run(workers=1, input_memory=12 * 8)[m]
    assert out.work.source[0]["initial_length"] == 12
    assert out.total[0, 0] == 4


@pytest.mark.parametrize("bad", [np.array([1j, 2j]), ["1", "2"], [1, np.inf], [1], [[1], [2]]])
def test_external_and_custom_rows_share_numeric_validation(bad):
    class Bad:
        def generate(self, rng, length):
            return bad

    for source in (inputs.generated(Bad(), length=2),
                   inputs.row_source("bad", [0], Bad().generate, length_hint=2)):
        m = Reader()
        m.source = source
        with pytest.raises(inputs.InputError, match="invalid rows"):
            cb.Experiment(m).run(workers=1)


def test_invalid_layouts_are_rejected_before_binding():
    from dataclasses import replace

    source = inputs.generated(Regions(), columns=("a", "b"))["a"]
    for column in (-1, 2, 0.5):
        with pytest.raises(inputs.InputError, match="column"):
            replace(source, column=column)
    with pytest.raises(inputs.InputError, match="columns"):
        inputs.generated(Regions(), columns=5)
    trace = inputs.trace([1, 2, 3, 4])
    for values in (trace.values.astype("f"), trace.values[::2], trace.values.reshape(2, 2)):
        with pytest.raises(inputs.InputError, match="contiguous"):
            replace(trace, values=values)
    m = Reader()
    m.source = replace(trace, fingerprint="changed")
    with pytest.raises(inputs.InputError, match="changed"):
        cb.Experiment(m)


def test_recorded_replay_outlives_the_provider():
    import gc
    import weakref

    def study():
        m = Reader()
        generator = VaryByLength()
        m.source = inputs.generated(generator, length=8, record=True)
        return cb.Experiment(m).run(workers=1)[m].source, weakref.ref(generator)

    record, provider = study()
    gc.collect()
    assert provider() is None
    np.testing.assert_array_equal(record.prefix(0, 0), np.arange(8, 13))


def test_cached_stream_identity_keeps_legacy_seed_derivation():
    expected = [37, 88, 52, 95]
    for _ in range(2):
        rng = inputs.trace_rng(2**60 + 33, "inventory.å")
        np.testing.assert_array_equal(rng.integers(0, 100, size=4), expected)
    with pytest.raises(inputs.InputError, match="tag"):
        inputs.trace_rng(0, None)


@pytest.mark.parametrize("data", [["1", "2"], [1 + 2j, 3j], [np.nan], [[1], [1, 2]]])
def test_recordings_and_custom_sources_reject_lossy_coercions(data):
    with pytest.raises(inputs.InputError):
        inputs.trace(data)
    with pytest.raises(inputs.InputError):
        inputs.row_source("custom", data, lambda rng, n: rng.random(n))


@pytest.mark.parametrize("record", [False, True])
def test_function_joint_paths_are_paired_and_chunk_independent(record):
    def demand(rng, n):
        x = rng.integers(10, 99, size=n)
        return np.column_stack((x, x + 100))

    m, study = market(demand, record=record)
    out = study.run(workers=3, input_memory=112, on_failure="raise")[m]
    assert study.snapshot._row_bytes <= 112
    assert out.north.source[0]["generator"].endswith(".demand")
    other, baseline = market(Regions())
    np.testing.assert_array_equal(out.income, baseline.run(workers=1)[other].income)
    for rep in range(6):
        x = out.north.prefix(0, rep)
        np.testing.assert_array_equal(x + 100, out.south.prefix(1, rep))
        np.testing.assert_array_equal(x, out.north.realization(1, rep).values)


def test_function_extension_replays_the_same_draws():
    history = np.arange(100)

    def demand(rng, n):
        return rng.choice(history, size=n)

    m = Reader()
    m.source = inputs.generated(demand, length=2, tag="sales",
                                prefix_stable=True, on_exhausted="extend")
    result = cb.Experiment(m, replications=4, seed=55).run(workers=2, on_failure="raise")
    np.testing.assert_array_equal(result[m].source.extended, 2)
    for rep, seed in enumerate(result.seeds[0]):
        expected = demand(inputs.trace_rng(seed, "sales"), 5)
        np.testing.assert_array_equal(result[m].source.prefix(0, rep), expected)
        assert result[m].total[0, rep] == expected.sum()


def test_callable_protocol_precedence_and_function_validation():
    class Both(Batches):
        def __call__(self, rng, n):
            raise AssertionError("batch should win")

    provider = Both()
    inputs.generated(provider, columns=("a", "b"))["a"].generate([np.random.default_rng()], 4)
    assert provider.batches == [1]
    with pytest.raises(inputs.InputError, match="callable"):
        inputs.generated(object())
    with pytest.raises(inputs.InputError, match="invalid rows"):
        inputs.generated(lambda rng, n: [1, np.nan]).generate([np.random.default_rng()], 2)


def test_same_function_on_distinct_fields_uses_independent_streams():
    def demand(rng, n):
        return rng.random(n)

    m = Market()
    m.north = m.south = inputs.generated(demand)
    m.price = cb.sweep(1.0, 2.0)
    result = cb.Experiment(m, window=cb.Window(duration=7), replications=3, seed=7).run(
        workers=2, input_memory=112, on_failure="raise")
    north, south = result[m].north, result[m].south
    assert north.source[0]["stream"] != south.source[0]["stream"]
    for rep, seed in enumerate(result.seeds[0]):
        for record in (north, south):
            expected = demand(inputs.trace_rng(seed, record.source[0]["stream"]), 7)
            for point in (0, 1):
                np.testing.assert_array_equal(record.prefix(point, rep), expected)
