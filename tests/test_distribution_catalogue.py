"""Every public parametric source runs through the same compiled input slot."""

import numpy as np
import pytest

import cimba as cb
from benchmark.distributions import catalogue
from cimba import inputs
from cimba.engine.abi import DISTRIBUTIONS


class Draw(cb.Model):
    value: cb.Input[float]
    sample: cb.Output[float]

    @cb.process
    def draw(self):
        self.sample = self.value.next()


@pytest.mark.parametrize("tag", [None, "catalogue:draw"])
def test_distribution_catalogue_uses_one_model_class(tag):
    dist = inputs.dist
    sources = catalogue()
    assert {source.method for source in sources} == set(DISTRIBUTIONS)
    for source in sources:
        source = getattr(dist, source.method)(**dict(source.parameters), tag=tag)
        model = Draw()
        model.value = source
        result = cb.Experiment(model, replications=8, seed=71).run(workers=1)
        assert not result.failed.any(), source.method
        assert np.isfinite(result[model].sample.values).all(), source.method
        assert result[model].value.source[0]["method"] == f"dist.{source.method}"
        assert result[model].value.source[0]["tag"] == tag
        for r in range(8):
            replay = result[model].value.rows(0, r)
            assert replay.tobytes() == result[model].sample.values[0, r:r + 1].tobytes()
            assert not replay.flags.writeable
        assert result.meta.compile.misses in (0, 1)


def test_invalid_distribution_sweep_is_rejected_before_native_run():
    model = Draw()
    model.value = inputs.dist.gamma(shape=cb.sweep(2.0, -1.0), scale=1.0)
    with pytest.raises(ValueError, match="gamma"):
        cb.Experiment(model)


class MeanDraw(cb.Model):
    value: cb.Input[float]
    mean: cb.Output[float]

    @cb.process
    def draw(self):
        total = 0.0
        for _ in range(20_000):
            total += self.value.next()
        self.mean = total / 20_000


@pytest.mark.parametrize("source, expected", [
    (inputs.dist.binomial(n=5, p=0.4), 2.0),
    (inputs.dist.negative_binomial(successes=3, p=0.5), 3.0),
    (inputs.dist.geometric(p=0.5), 2.0),
    (inputs.dist.hyperexponential([1.0, 3.0], [0.5, 0.5]), 2.0),
    (inputs.dist.hypoexponential([1.0, 3.0]), 4.0),
])
def test_distribution_means(source, expected):
    model = MeanDraw()
    model.value = source
    observed = cb.Experiment(model, seed=98).run(workers=1)[model].mean.values[0, 0]
    assert abs(observed - expected) < 0.15


def test_only_reruns_selected_trials_with_original_seeds():
    model = Draw()
    model.value = inputs.dist.normal(mean=2.0, sd=1.0)
    experiment = cb.Experiment(model, replications=6, seed=310)
    full = experiment.run(workers=2)
    focused = experiment.only(trials=[4, 1], workers=1)
    assert focused[model].sample.values[:, 0].tolist() == [
        full[model].sample.values[0, 4],
        full[model].sample.values[0, 1],
    ]
    assert focused.meta.compile.misses == 0


class Wrapper(cb.Model):
    draw: Draw


def test_tagged_streams_survive_tree_refactors_and_replay_exactly():
    flat = Draw()
    nested = Wrapper()
    nested.draw = Draw()
    renamed = type("Renamed", (cb.Model,), {"__annotations__": {"sampler": Draw}})()
    renamed.sampler = Draw()
    draws = []
    for root, model in ((flat, flat), (nested, nested.draw), (renamed, renamed.sampler)):
        model.value = inputs.dist.normal(tag="vendor:7:lateness")
        experiment = cb.Experiment(root, replications=6, seed=71)
        result = experiment.run(workers=2, on_failure="raise")
        draws.append(result[model].sample.values)
        for r in range(6):
            assert result[model].value.rows(0, r).tolist() == [draws[-1][0, r]]
        focused = experiment.only(trials=[4], workers=1)
        assert focused[model].sample[0, 0] == draws[-1][0, 4]
    assert np.array_equal(draws[0], draws[1])
    assert np.array_equal(draws[0], draws[2])
    assert len(set(draws[0][0])) == 6


def test_untagged_stream_keeps_path_identity_and_tags_select_distinct_streams():
    model = Draw()
    seen = {}
    for tag in (None, "draw.value", "other"):
        model.value = inputs.dist.normal(tag=tag)
        seen[tag] = cb.Experiment(model, seed=71).run(workers=1)[model].sample[0, 0]
    assert seen[None] == seen["draw.value"]
    assert seen[None] != seen["other"]


def test_parameter_sweep_preserves_stream_tag():
    model = Draw()
    model.value = inputs.dist.normal(mean=cb.sweep(0.0, 10.0), tag="swept")
    result = cb.Experiment(model, replications=3, seed=71).run(workers=1)
    assert all(source["tag"] == "swept" for source in result[model].value.source)
    assert np.allclose(np.diff(result[model].sample.values, axis=0), 10.0)
    for p in range(2):
        assert result[model].value.rows(p, 0)[0] == result[model].sample[p, 0]


def test_distribution_tag_requires_a_string():
    with pytest.raises(inputs.InputError, match="tag must be a string"):
        inputs.dist.normal(tag=123)


@pytest.mark.parametrize("tag", ["", " ", 42])
def test_invalid_stream_identity_is_rejected_consistently(tag):
    for factory in (
        lambda: inputs.dist.gamma(shape=2, tag=tag),
        lambda: inputs.row_source("x", [1], lambda rng, n: rng.random(n), tag=tag),
        lambda: inputs.generated(lambda rng, n: rng.random(n), columns=("x",), tag=tag),
    ):
        with pytest.raises(inputs.InputError, match="tag"):
            factory()


def test_numeric_parameters_are_validated_and_packed_by_name():
    with pytest.raises(inputs.InputError):
        inputs.dist.exponential(mean=np.float32(-1))
    with pytest.raises(inputs.InputError):
        inputs.dist.uniform(low=np.int32(2), high=np.int32(1))
    with pytest.raises(inputs.InputError):
        inputs.dist.lognormal(mean=np.float32(np.nan))
    model = Draw()
    model.value = inputs.dist.gamma(shape=cb.sweep(np.float32(0.5), np.float32(-1)))
    with pytest.raises(ValueError, match="gamma"):
        cb.Experiment(model)

    model.value = cb.sweep(
        inputs.dist.normal(mean=np.int64(10), sd=np.float32(2)),
        inputs.DistributionSource("normal", (("sd", 2), ("mean", 10))),
        inputs.dist.normal(),
        inputs.DistributionSource("normal", ()),
    )
    out = cb.Experiment(model, replications=10, seed=103).run(workers=1)[model]
    np.testing.assert_array_equal(out.sample[0], out.sample[1])
    np.testing.assert_array_equal(out.sample[2], out.sample[3])


@pytest.mark.parametrize("value", [np.nan, np.inf, "1", 10**400])
def test_numeric_tables_reject_invalid_values_and_probabilities(value):
    for bad in (
        lambda: inputs.dist.hypoexponential([value]),
        lambda: inputs.dist.hyperexponential([1], [value]),
        lambda: inputs.dist.categorical([value], [1]),
        lambda: inputs.dist.categorical([1], [value]),
    ):
        with pytest.raises(inputs.InputError):
            bad()


@pytest.mark.parametrize("value", [np.float32(np.nan), float("inf"), 1.5, 2**64])
def test_integer_parameters_must_be_representable(value):
    for factory in (
        lambda: inputs.dist.binomial(n=value, p=0.5),
        lambda: inputs.dist.negative_binomial(successes=value, p=0.5),
        lambda: inputs.dist.erlang(k=value, mean=1),
        lambda: inputs.dist.dice(low=0, high=value),
    ):
        with pytest.raises(inputs.InputError):
            factory()


def test_nested_sweeps_report_an_actionable_error():
    model = Draw()
    model.value = cb.sweep(inputs.dist.normal(mean=cb.sweep(0, 1)), inputs.trace([2]))
    with pytest.raises(ValueError, match="nested sweeps"):
        cb.Experiment(model)
