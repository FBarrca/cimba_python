from dataclasses import replace

import numpy as np
import pytest

import cimba as cb
from benchmark.distributions import Stream, catalogue
from cimba import inputs
from cimba.results import Samples


def _check_input(*args, **kwargs):
    with pytest.warns(DeprecationWarning, match="0.13"):
        return cb.analysis.check_input(*args, **kwargs)


def test_summary_masks_failures_and_compare_is_paired():
    samples = Samples(np.array([[1.0, 2.0, np.nan],
                                [2.0, 4.0, 10.0]]))
    with pytest.warns(DeprecationWarning, match="0.13"):
        readout = cb.analysis.summary(samples, confidence=.9)
    assert isinstance(readout, cb.analysis.Summary)
    np.testing.assert_allclose((readout.lower, readout.upper),
                               samples.summary().confidence_interval(.9))
    np.testing.assert_array_equal(readout.n, [2, 3])
    assert readout.mean[0] == 1.5
    with pytest.warns(DeprecationWarning, match="0.13"):
        comparison = cb.analysis.compare(samples.values.tolist(), a=0, b=1, confidence=.9)
    assert isinstance(comparison, cb.analysis.Comparison)
    np.testing.assert_allclose((comparison.lower, comparison.upper),
                               samples.compare(a=0, b=1).confidence_interval(.9))
    assert comparison.n == 2
    assert comparison.difference == 1.5


def test_legacy_interval_report_requires_two_pairs():
    with pytest.warns(DeprecationWarning, match="0.13"):
        comparison = cb.analysis.compare([[2, np.nan], [3, 5]], a=0, b=1)
    assert comparison.n == 1
    assert np.isnan([comparison.difference, comparison.lower, comparison.upper]).all()


def test_check_generated_input_against_reference():
    data = np.random.default_rng(17).exponential(2.0, size=1000)
    source = inputs.generated(lambda rng, n: rng.choice(data, size=n))
    report = _check_input(source, reference=data, n=1000, seed=10)
    assert isinstance(report, cb.analysis.InputCheck)
    assert "0.13" in type(report).__deprecated__
    assert abs(report.generated_mean - report.reference_mean) < 0.2
    assert len(report.generated_acf) == 11
    assert len(report.generated_pacf) == 11


@pytest.mark.parametrize("source", catalogue(), ids=lambda source: source.method)
def test_distribution_check_uses_the_trial_sampler_and_stream(source):
    reference = np.random.default_rng(11).normal(size=256)
    model = Stream()
    model.count = 256
    model.value = replace(source, tag="diagnostic")
    result = cb.Experiment(model, seed=634).run(workers=1, on_failure="raise")
    row = result[model].value.prefix(0, 0)
    assert np.cumsum(row)[-1] == result[model].total[0, 0]
    report = _check_input(model.value, reference=reference, n=len(row),
                          seed=result.seeds[0, 0])
    assert report.generated_mean == row.mean()
    assert report.generated_variance == row.var(ddof=1)
    assert len(report.generated_pacf) == 11


def test_distribution_check_needs_a_single_parameter_setting():
    source = inputs.dist.normal(mean=cb.sweep(1.0, 2.0))
    with pytest.raises(ValueError, match="sweep"):
        _check_input(source, reference=[1., 2., 4.])


def test_check_joint_input_preserves_cross_correlation():
    a = np.arange(1.0, 101.0)
    panel = {"a": a, "b": 3.0 * a}
    values = np.column_stack(list(panel.values()))
    joint = inputs.generated(lambda rng, n: rng.choice(values, size=n), columns=("a", "b"))
    report = _check_input(joint, reference=panel, n=300, seed=14)
    assert isinstance(report, cb.analysis.JointInputCheck)
    assert "0.13" in type(report).__deprecated__
    assert report.keys == ("a", "b")
    assert len(report.members) == 2
    np.testing.assert_allclose(report.reference_correlation[0, 1], 1.0)
    np.testing.assert_allclose(report.generated_correlation[0, 1], 1.0)
    assert not report.generated_correlation.flags.writeable


def test_joint_diagnostics_share_one_resample_for_all_statistics():
    panel = np.arange(120, dtype=np.float64).reshape(40, 3)
    calls = []

    def draw(rng, n):
        calls.append(n)
        return rng.choice(panel, size=n)

    members = inputs.generated(draw, columns=("a", "b", "c"))
    reference = [_check_input(members[key], reference=panel[:, i], n=80, seed=3)
                 for i, key in enumerate(members)]
    calls.clear()
    diagnostic = _check_input(members, reference=panel, n=80, seed=3)
    assert calls == [80]
    assert diagnostic.members == tuple(reference)
    np.testing.assert_allclose(diagnostic.generated_correlation, np.ones((3, 3)))
