"""Cross-path contracts for planning, row ownership, retries and collection."""

from dataclasses import replace
import gc
from unittest.mock import Mock
import weakref

import numpy as np
import pytest

import cimba as cb
from cimba.experiments import ExperimentConfigError, TrialsFailed, design, trial_seed
from cimba.results import TrialFailure


def source(length=16, **options):
    return cb.inputs.row_source("draws", [0.0], lambda rng, n: rng.random(n),
                                length_hint=length, **options)


class Reader(cb.Model):
    count: cb.Param[int] = 1
    values: cb.Input[float] = source()
    total: cb.Output[float] = 0.0
    history: cb.Dataset = cb.Dataset()

    @cb.process
    def read(self):
        for _ in range(self.count):
            value = self.values.next()
            self.total += value
            self.history.record(value)


class Choice(cb.Model):
    node: Reader
    scale: cb.Param[int] = 1


def test_table_uses_the_original_paths_of_repeated_instances_and_collections():
    class Network(cb.Model):
        east: Reader
        west: Reader
        stores: list[Reader]

    network = Network()
    network.east, network.west = Reader(), Reader()
    network.stores = [Reader(), Reader()]
    for i, reader in enumerate([network.east, network.west, *network.stores]):
        reader.values = cb.inputs.trace([10.0 + i])
    study = cb.Experiment(network, replications=2)
    results = study.run(workers=1)
    network.stores.reverse()  # Export uses the configured tree, even after edits.
    assert results.to_table() == [
        {"point": 0, "replication": r, "seed": int(results.seeds[0, r]),
         "failed": False, "reason": "", "network.east.total": 10., "network.west.total": 11.,
         "network.stores[0].total": 12., "network.stores[1].total": 13.}
        for r in range(2)
    ]
    assert results.failures() == []


def test_focus_and_failures_keep_original_coordinates_through_structural_groups():
    root = Choice()
    good, bad = Reader(), Reader()
    good.values = bad.values = cb.inputs.trace([8.])
    bad.count = 2
    root.node = cb.sweep(good, bad)
    study = cb.Experiment(root, replications=3, seeds=np.arange(6).reshape(2, 3) + 10)
    full = study.run(workers=2)
    reason = "choice.node.values exhausted after 1 values"
    assert full.failures() == [TrialFailure(1, r, 13 + r, reason) for r in range(3)]
    row = full.to_table()[0]
    assert row["choice.node#0.total"] == 8.
    assert np.isnan(row["choice.node#1.total"])

    selected = [(0, 1), 5, (1, 0), (1, 2)]
    focused = study.only(trials=iter(selected), workers=2)
    assert focused.failed.tolist() == [[False], [True], [True], [True]]
    assert [(row["point"], row["replication"], row["seed"]) for row in focused.to_table()] == [
        (0, 1, 11), (1, 2, 15), (1, 0, 13), (1, 2, 15)]
    failures = focused.failures()
    assert failures == [full.failures()[i] for i in (2, 0, 2)]
    assert study.only(trials=failures).failures() == failures
    with pytest.raises(TrialsFailed, match="point 1, replication 2, seed 15") as caught:
        study.only(trials=selected, on_failure="raise")
    assert caught.value.failure == failures[0]


def test_raise_reports_the_original_replication_from_a_later_memory_chunk():
    class Limited(cb.Model):
        switch: cb.Input[float] = source(1, tag="switch")
        values: cb.Input[float] = cb.inputs.trace([2.])
        total: cb.Output[float]

        @cb.process
        def run(self):
            self.total = self.values.next()
            if self.switch.next() > 0.5:
                self.total += self.values.next()

    # Only the last seed draws a value above 0.5 on the switch stream.
    study = cb.Experiment(Limited(), replications=4, seeds=np.array([1, 4, 5, 2]))
    full = study.run(input_memory=16)
    assert full.meta.chunks == 2
    failure, = full.failures()
    assert (failure.point, failure.replication, failure.seed) == (0, 3, 2)
    with pytest.raises(TrialsFailed, match="point 0, replication 3, seed 2") as caught:
        study.run(input_memory=16, on_failure="raise")
    assert caught.value.failure == failure
    study.seeds[3] = 5
    replay = study.only(trials=[caught.value.failure, (0, 3)])
    assert replay.seeds.tolist() == [[2], [5]]
    assert replay.failures() == [failure]
    assert study.seeds[3] == 5


@pytest.mark.parametrize("trial", [-1, 6, 1.5, True, (-1, 0), (2, 0), (0, -1), (0, 3),
                                   (0, 1.5), (True, 1), (0,), (0, 1, 2)])
def test_focus_checks_each_coordinate_before_flattening(trial):
    model = Reader()
    model.count = cb.sweep(1, 2)
    with pytest.raises(ExperimentConfigError):
        cb.Experiment(model, replications=3).only(trials=[trial])


@pytest.mark.parametrize("seed", [0, 7, 2**32 - 1, 2**32, 2**64 - 1, 2**137 + 17])
@pytest.mark.parametrize("seeding", ["common", "independent"])
def test_seed_grid_matches_scalar_numpy_coordinates(seed, seeding):
    grid = design.seed_grid(seed, 17, points=7, seeding=seeding)
    assert grid.dtype == np.uint64
    expected = [[trial_seed(seed, r, p, seeding=seeding) for r in range(17)]
                for p in range(1 if seeding == "common" else 7)]
    np.testing.assert_array_equal(grid, np.asarray(expected, dtype=np.uint64))


def test_seed_grid_retains_scalar_validation():
    with pytest.raises(ValueError, match="non-negative"):
        design.seed_grid(-1, 1)
    with pytest.raises(ValueError, match="seeding"):
        design.seed_grid(1, 1, seeding="invalid")


def test_common_seed_work_is_per_replication_and_selection_keeps_duplicates(monkeypatch):
    root = Choice()
    root.node = cb.sweep([Reader() for _ in range(4)])
    root.scale = cb.sweep(*range(64))
    derive = Mock(wraps=design.SeedSequence)
    monkeypatch.setattr(design, "SeedSequence", derive)
    experiment = cb.Experiment(root, replications=32, seed=7)
    selected = [8191, 0, 8191, 32, 31]
    focused = experiment.only(trials=selected)
    assert derive.call_count == 2
    derive.reset_mock()
    result = experiment.run(workers=2)
    assert derive.call_count == 32
    assert result.meta.variants == 4
    derive.reset_mock()
    np.testing.assert_array_equal(experiment.only(trials=selected).seeds, focused.seeds)
    assert derive.call_count == 0
    np.testing.assert_array_equal(focused.seeds[:, 0], result.seeds.flat[selected])
    assert focused.levels(root.scale) == (63, 0, 63, 1, 0)


def test_derived_seeds_follow_configuration_and_explicit_seeds_take_precedence(monkeypatch):
    model = Reader()
    model.count = cb.sweep(1, 2)
    derive = Mock(wraps=design.SeedSequence)
    monkeypatch.setattr(design, "SeedSequence", derive)
    experiment = cb.Experiment(model, replications=3, seeding="independent", seed=17)
    first = experiment.run(workers=1)
    repeat = experiment.run(workers=2)
    assert derive.call_count == 6
    assert not np.shares_memory(first.seeds, repeat.seeds)
    np.testing.assert_array_equal(first.seeds, repeat.seeds)
    experiment.seed = 18
    changed = experiment.run(workers=1)
    assert derive.call_count == 12
    assert changed.seeds[1, 2] == np.random.SeedSequence([18, 2, 1]).generate_state(1, np.uint64)[0]
    experiment.seeding = "common"
    common = experiment.run(workers=1)
    assert derive.call_count == 15
    np.testing.assert_array_equal(common.seeds[0], common.seeds[1])
    experiment.seeds = np.arange(3, dtype=np.uint64)
    np.testing.assert_array_equal(experiment.run(workers=1).seeds, [[0, 1, 2]] * 2)
    experiment.seeds[0] = 9
    np.testing.assert_array_equal(experiment.only(trials=[3, 0]).seeds, [[9], [9]])
    assert derive.call_count == 15


@pytest.mark.parametrize("kind", ["independent", "vector", "matrix"])
def test_selected_seed_coordinates_do_not_depend_on_group_order(kind):
    root = Choice()
    left, right = Reader(), Reader()
    root.node = cb.sweep(left, right)
    root.scale = cb.sweep(1, 2)
    explicit = {"independent": None, "vector": np.arange(3) + 10,
                "matrix": np.arange(12).reshape(4, 3) + 20}[kind]
    experiment = cb.Experiment(root, replications=3, seed=42, seeding="independent",
                               seeds=explicit)
    selected = [11, 0, 5, 6, 11]
    pairs = [divmod(np.int64(index), 3) for index in selected]
    focused = experiment.only(trials=pairs)
    full = experiment.run(workers=2)
    np.testing.assert_array_equal(experiment.only(trials=selected).seeds, focused.seeds)
    assert [(row["point"], row["replication"]) for row in focused.to_table()] == pairs
    if explicit is None:
        expected = [[trial_seed(42, r, p, seeding="independent") for r in range(3)]
                    for p in range(4)]
    else:
        expected = np.broadcast_to(explicit, (4, 3))
    np.testing.assert_array_equal(full.seeds, np.asarray(expected, dtype=np.uint64))
    np.testing.assert_array_equal(focused.seeds[:, 0], full.seeds.flat[selected])
    for node in left, right:
        np.testing.assert_array_equal(focused[node].total.values[:, 0],
                                      full[node].total.values.flat[selected])
    assert focused.levels(root.node) == (right, left, left, right, right)


def test_constant_fields_are_validated_once_and_binding_views_are_immutable(monkeypatch):
    root = Choice()
    root.node = Reader()
    root.scale = cb.sweep(*range(32))
    validate = Mock(wraps=design.scalar_value)
    monkeypatch.setattr(design, "scalar_value", validate)
    experiment = cb.Experiment(root, replications=2)
    assert validate.call_count == 1 + 32
    first = experiment.design.points[0].bindings
    assert list(first) == [(root, "node"), (root, "scale"), (root.node, "count"),
                           (root.node, "values"), (root.node, "total"), (root.node, "history")]
    assert first.copy() == dict(first)
    assert tuple(reversed(first)) == tuple(reversed(dict(first)))
    assert repr(first) == repr(type(first)(dict(first)))
    assert first | {(root, "scale"): 8} == dict(first) | {(root, "scale"): 8}
    assert {} | first == dict(first)
    with pytest.raises(TypeError):
        first[root, "scale"] = 2
    experiment.run(workers=1)
    experiment.only(trials=[4, 2, 0])
    assert validate.call_count == 1 + 32


def test_optimizer_reproduction_never_rebinds_the_live_model():
    writes = []

    class Watched:
        def __set__(self, obj, value):
            writes.append(value)
            vars(obj)["count"] = value

    class Candidate(Reader):
        count: cb.Param[int] = Watched()

    model = Candidate()
    model.count = decision = cb.decision(1, 6, step=1)
    study = cb.Optimization(model, minimize=lambda result: result[model].total,
                            replications=2)
    model.count = 6
    writes.clear()
    result = study.experiment({decision: 3}).run(workers=1)
    assert not writes
    assert model.count == 6
    np.testing.assert_array_equal(result[model].values.consumed, [[3, 3]])


class Settings(cb.Model):
    pool: cb.Resource = cb.Resource()
    initial: cb.Output[int]

    @cb.process
    def inspect(self):
        self.initial = self.pool.capacity()


def test_entity_settings_and_capture_mask_are_taken_together_on_first_prepare():
    model = Settings()
    experiment = cb.Experiment(model)
    model.pool.initial_capacity = 5
    assert experiment.run(workers=1)[model].initial[0, 0] == 5
    model.pool.initial_capacity = 7
    model.pool.capture()
    prepared = experiment.run(workers=1)
    assert prepared[model].initial[0, 0] == 5
    assert not hasattr(prepared[model], "pool")
    fresh = cb.Experiment(model).run(workers=1)
    assert fresh[model].initial[0, 0] == 7
    assert isinstance(fresh[model].pool, cb.Signal)


def test_row_budget_counts_only_the_sources_and_seeds_each_point_uses():
    model = Reader()
    model.values = cb.sweep(source(32), source(32))
    experiment = cb.Experiment(model, replications=4, seeding="independent")
    with pytest.raises(ExperimentConfigError, match=r"one replication \(512 bytes\)"):
        experiment.run(input_memory=511)
    small = experiment.run(input_memory=512)
    assert small.meta.chunks == 4
    assert experiment.snapshot._row_bytes == 512
    large = experiment.run(input_memory=1024)
    assert large.meta.chunks == 2
    np.testing.assert_array_equal(small[model].total, large[model].total)


def test_budget_deduplicates_seeds_and_handles_unequal_chunks():
    model = Reader()
    seeds = np.array([3, 3, 3, 4, 5, 6, 6, 7])
    experiment = cb.Experiment(model, replications=len(seeds), seeds=seeds)
    small = experiment.run(workers=1, input_memory=16 * 8 * 2)
    assert [b["trials"] for b in small.meta.native_batches] == [4, 3, 1]
    assert small.meta.chunks == 3
    np.testing.assert_array_equal(small[model].total,
                                  experiment.run(workers=2)[model].total)
    for r in range(len(seeds)):
        assert small[model].values.rows(0, r)[0] == small[model].total[0, r]


def test_structural_variants_use_the_same_cached_rows_for_the_same_stream():
    draw = Mock(side_effect=lambda rng, n: rng.random(n))
    shared = cb.inputs.row_source("shared", [0.0], draw, tag="demand", length_hint=8)
    root = Choice()
    left, right = Reader(), Reader()
    left.values = right.values = shared
    root.node = cb.sweep(left, right)
    experiment = cb.Experiment(root, replications=4, seeds=np.array([9, 3, 5, 3]))
    result = experiment.run(workers=2, input_memory=3 * 8 * 8)
    assert draw.call_count == 3
    np.testing.assert_array_equal(result[left].total[0], result[right].total[1])
    experiment.run(workers=1)
    assert draw.call_count == 3
    assert experiment.snapshot._row_bytes == 3 * 8 * 8


@pytest.mark.parametrize("kind", ["short", "missing", "nonfinite"])
def test_custom_batch_generator_cannot_expose_an_invalid_row_to_native_code(kind):
    class Custom(cb.inputs.GeneratedRows):
        def generate(self, rngs, length):
            if kind == "short":
                return np.zeros((len(rngs), length - 1))
            if kind == "missing":
                return np.zeros((len(rngs) - 1, length))
            return np.full((len(rngs), length), np.nan)

    model = Reader()
    model.values = Custom(**vars(source()))
    with pytest.raises(cb.inputs.InputError, match="draws: generator returned invalid rows"):
        cb.Experiment(model, replications=3).run(workers=1)


def test_results_outlive_grouped_chunked_snapshots_and_cache():
    root = Choice()
    left, right = Reader(), Reader()
    left.history.capture()
    right.history.capture()
    root.node = cb.sweep(left, right)
    experiment = cb.Experiment(root, replications=3)
    snapshot = weakref.ref(experiment.snapshot)
    variants = [weakref.ref(s) for s in experiment._variants.values()]
    cache = weakref.ref(experiment.snapshot._rows)
    full = experiment.run(workers=1, input_memory=128)
    focused = experiment.only(trials=[5, 3, 5])
    assert experiment.snapshot._row_bytes <= 3 * 128
    del experiment
    gc.collect()
    assert snapshot() is None and cache() is None and all(ref() is None for ref in variants)
    for model, p in ((left, 0), (right, 1)):
        for r in range(3):
            assert full[model].values.rows(p, r).item() == full[model].total[p, r]
        assert full[model].values.source[1 - p] is None
        assert full[model].history.trial(1 - p, 0)[1].size == 0
        with pytest.raises(KeyError, match="not part of design point"):
            full[model].values.rows(1 - p, 0)
    assert focused[left].values.source == (None,) * 3
    assert focused[left].history.trial(0, 0)[1].size == 0
    with pytest.raises(KeyError):
        focused[left].values.rows(0, 0)
    np.testing.assert_array_equal(focused[right].values.rows(2, 0),
                                  full[right].values.rows(1, 2))


def test_dense_retries_account_for_four_calls_and_each_slot_extension():
    model = Reader()
    model.count = 100
    result = cb.Experiment(model, replications=128).run(workers=4, on_failure="raise")
    assert result.meta.native_calls == 4
    assert result.meta.extensions == 384
    assert [b["trials"] for b in result.meta.native_batches] == [128] * 4
    assert all(b["candidates"] == 1 for b in result.meta.native_batches)
    assert sum(b["native_wall_time"] for b in result.meta.native_batches) == result.meta.native_wall_time
    assert (result[model].values.extended == 3).all()
    assert (result[model].values.consumed == 100).all()
    chunked = cb.Experiment(model, replications=128).run(workers=2, input_memory=4096)
    assert chunked.meta.native_calls == 16 and chunked.meta.chunks == 4
    assert chunked.meta.extensions == 384
    np.testing.assert_array_equal(result[model].total, chunked[model].total)


def test_sparse_ranges_keep_successful_captures_and_count_candidates():
    model = Reader()
    model.count = cb.sweep(1, 17, 18, 1, 32, 1)
    model.history.capture()
    result = cb.Experiment(model, replications=2).run(workers=3, on_failure="raise")
    assert [(b["trials"], b["candidates"]) for b in result.meta.native_batches] == [
        (12, 6), (4, 2), (2, 1)]
    for p, r in np.ndindex(result.seeds.shape):
        values = result[model].values.rows(p, r)
        np.testing.assert_array_equal(result[model].history.trial(p, r)[1], values)
        assert sum(values) == result[model].total[p, r]


def test_earliest_trial_error_wins_even_if_it_requires_more_extensions():
    def first(rng, n):
        if n == 4:
            raise ValueError("first trial")
        return np.zeros(n)

    def second(rng, n):
        if n == 2:
            raise ValueError("second trial")
        return np.zeros(n)

    model = Reader()
    model.count = 4
    model.values = cb.sweep(*[cb.inputs.row_source("error", [0], draw, length_hint=1)
                              for draw in (first, second)])
    with pytest.raises(ValueError, match="first trial"):
        cb.Experiment(model).run(workers=2)


@pytest.mark.parametrize("maximum,extensions,reason", [
    (64, 6, "requested length 65 exceeds maximum 64"), (7, 3, "requested length 8 exceeds maximum 7")])
def test_extension_limits_preserve_first_failed_batch(maximum, extensions, reason):
    model = Reader()
    model.count = 100
    model.values = source(1, max_length=maximum)
    experiment = cb.Experiment(model, replications=5)
    result = experiment.run(input_memory=16)
    assert result.failed.all()
    assert np.isnan(result[model].total.values).all()
    assert (result[model].values.extended == extensions).all()
    assert (result.failure_reasons == f"reader.values: {reason}").all()
    with pytest.raises(TrialsFailed, match=f"2 trials failed: reader.values: {reason}"):
        experiment.run(input_memory=16, on_failure="raise")


class Pair(cb.Model):
    x: cb.Input[float]
    y: cb.Input[float]
    total: cb.Output[float]

    @cb.process
    def combine(self):
        self.total = self.x.next() + self.y.next()


def test_joint_generation_is_scoped_to_the_panel_stream_seed_and_length(monkeypatch):
    panel = cb.inputs.bootstrap.joint([np.arange(12), np.arange(12) + 100],
                                      mean_block=3, tag="paired")
    members = [replace(panel[i], length_hint=10) for i in range(2)]
    indices = Mock(wraps=cb.inputs.bootstrap.stationary_indices)
    monkeypatch.setattr(cb.inputs.bootstrap, "stationary_indices", indices)
    model = Pair()
    model.x, model.y = members
    experiment = cb.Experiment(model, replications=4, seeds=np.array([1, 5, 5, 7]))
    result = experiment.run(workers=2)
    assert indices.call_count == 3
    experiment.run(workers=1)
    assert indices.call_count == 3
    for r in range(4):
        assert result[model].y.rows(0, r)[0] == 100 + result[model].x.rows(0, r)[0]
    for change in ({"tag": "other"}, {"length_hint": 11}):
        indices.reset_mock()
        model.y = replace(members[1], **change)
        cb.Experiment(model).run(workers=1)
        assert indices.call_count == 2
    model.y = replace(members[1], fingerprint="changed")
    with pytest.raises(cb.inputs.InputError, match="reference data changed"):
        cb.Experiment(model).run(workers=1)


class Cell(cb.Model):
    hits: int = 0


class Mutable(cb.Model):
    cell: Cell
    target: cb.Ref[Cell]
    links: list[cb.Ref[Cell]]
    first: cb.Input[float]
    second: cb.Input[float]
    scale: cb.Input[float] = cb.inputs.dist.uniform()
    state: cb.Array[float]
    history: cb.Dataset = cb.Dataset()
    total: cb.Output[float] = 15.0

    @cb.process
    def read(self):
        scale = self.scale.next()
        for i in range(10):
            self.target.hits += 1
            j = i % len(self.state)
            self.state[j] += self.first.next() * scale
            self.total += self.state[j] + self.links[0].hits + self.second.next()
            self.history.record(self.total)


def test_in_place_reset_restores_arrays_aliases_cursors_and_multiple_extended_slots():
    model = Mutable()
    model.cell = Cell()
    model.target = model.cell
    model.links = [model.cell, None]
    model.state = cb.sweep(cb.Array([3.0, 1.0, 7.0]), cb.Array(5))
    model.history.capture()
    model.first, model.second = source(2), source(4)
    short = cb.Experiment(model, replications=4, seeding="independent", seed=72)
    model.first, model.second = source(16), source(16)
    long = cb.Experiment(model, replications=4, seeding="independent", seed=72)
    result = short.run(workers=4, on_failure="raise")
    reference = long.run(workers=1, on_failure="raise")
    assert result.meta.extensions == 40
    assert (result[model].first.extended == 3).all()
    assert (result[model].second.extended == 2).all()
    assert (result[model].scale.consumed == 1).all()
    np.testing.assert_array_equal(result[model].total, reference[model].total)
    for p, r in np.ndindex(result.seeds.shape):
        np.testing.assert_array_equal(result[model].history.trial(p, r)[1],
                                      reference[model].history.trial(p, r)[1])
