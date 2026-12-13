"""Replication statistics, paired failures and the NumPy array protocol."""

import warnings

import numpy as np
import pytest
from scipy import stats

import cimba as cb


def test_statistics_use_replications_and_skip_missing_values_without_warnings():
    values = np.array([[10., 11., 12., 13., 14.],
                       [np.nan, 2., np.inf, -np.inf, 6.],
                       [np.nan, np.nan, np.nan, 17., np.nan],
                       [np.nan, np.nan, np.nan, np.nan, np.nan]])
    samples = cb.Samples(values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = samples.summary()
        np.testing.assert_array_equal(summary.count, [5, 2, 1, 0])
        np.testing.assert_allclose(summary.mean, [12, 4, 17, np.nan])
        np.testing.assert_allclose(summary.std, [np.sqrt(2.5), np.sqrt(8), np.nan, np.nan])
        np.testing.assert_allclose(summary.standard_error, [np.sqrt(.5), 2, np.nan, np.nan])
        np.testing.assert_array_equal(samples.mean(), summary.mean)
        np.testing.assert_array_equal(samples.std(), summary.std)
        np.testing.assert_allclose(samples.quantile(.95), [13.8, 5.8, 17, np.nan])
        np.testing.assert_allclose(samples.quantile([0, .5, 1]),
                                   [[10, 2, 17, np.nan], [12, 4, 17, np.nan], [14, 6, 17, np.nan]])
        lower, upper = summary.confidence_interval(.95)
    assert np.isnan(lower[2:]).all() and np.isnan(upper[2:]).all()
    for i, count in enumerate([5, 2]):
        expected = stats.t.interval(.95, count - 1, loc=summary.mean[i],
                                    scale=summary.standard_error[i])
        np.testing.assert_allclose([lower[i], upper[i]], expected)
    for arr in (summary.mean, summary.count, summary.std, summary.standard_error):
        assert not arr.flags.writeable
    assert values.flags.writeable
    assert not samples.values.flags.writeable


@pytest.mark.parametrize("confidence", [.5, .9, .95, .99, .99999])
def test_comparison_subtracts_within_each_valid_pair(confidence):
    samples = cb.Samples(np.array([[100, np.nan, 8, 10, 15, np.inf, 90],
                                   [103, 99, 9, np.nan, 12, 1, 96]]))
    diff = samples.compare(a=0, b=1)
    expected = np.array([3., 1., -3., 6.])
    assert (diff.a, diff.b, diff.count) == (0, 1, len(expected))
    assert diff.difference == expected.mean()
    assert diff.std == pytest.approx(expected.std(ddof=1))
    assert diff.standard_error == pytest.approx(stats.sem(expected))
    interval = stats.t.interval(confidence, len(expected) - 1,
                                loc=expected.mean(), scale=stats.sem(expected))
    np.testing.assert_allclose(diff.confidence_interval(confidence), interval)
    reverse = samples.compare(a=1, b=0)
    assert reverse.difference == -diff.difference
    np.testing.assert_allclose(reverse.confidence_interval(confidence),
                               [-interval[1], -interval[0]])
    assert samples.compare(a=1, b=1).confidence_interval(confidence) == (0., 0.)


def test_one_pair_estimates_the_difference_but_cannot_estimate_variability():
    samples = cb.Samples(np.array([[2., np.nan], [5., 8.], [np.nan, np.inf]]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one = samples.compare(a=0, b=1)
        none = samples.compare(a=1, b=2)
        assert one.count == 1 and one.difference == 3.
        assert none.count == 0 and np.isnan(none.difference)
        for diff in (one, none):
            assert np.isnan(diff.std) and np.isnan(diff.standard_error)
            assert np.isnan(diff.confidence_interval()).all()


@pytest.mark.parametrize("shape", [(3, 0), (0, 3), (0, 0)])
def test_empty_axes_are_well_defined(shape):
    samples = cb.Samples(np.empty(shape))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        summary = samples.summary()
        assert summary.count.shape == (shape[0],)
        assert not summary.count.any()
        for row in (samples.mean(), samples.std(), summary.standard_error, samples.quantile(.5),
                    *summary.confidence_interval()):
            assert row.shape == (shape[0],) and np.isnan(row).all()


@pytest.mark.parametrize("bad", [0, 1, -1, 1.1, np.nan, np.inf, "0.95", None])
def test_confidence_validated_for_summary_and_comparison(bad):
    samples = cb.Samples(np.arange(6).reshape(2, 3))
    for report in (samples.summary(), samples.compare(a=0, b=1)):
        with pytest.raises(ValueError, match="confidence"):
            report.confidence_interval(bad)


@pytest.mark.parametrize("bad", [-.01, 1.01, np.inf, np.nan, [0, 2], "0.95", [[.5]]])
def test_quantile_validates_the_probability_even_when_all_replications_fail(bad):
    with pytest.raises(ValueError, match="probabilities"):
        cb.Samples(np.full((5, 2), np.nan)).quantile(bad)


@pytest.mark.parametrize("shape", [(50, 1), (1024, 17), (8, 4096)])
def test_quantiles_match_numpy_with_unequal_counts_and_unsorted_probabilities(shape):
    rng = np.random.default_rng(42)
    values = rng.normal(size=shape)
    values[rng.random(shape) < np.linspace(0, 1, shape[0])[:, None]] = -np.inf
    before = values.copy()
    samples = cb.Samples(values)
    q = np.array([1., .95, .25, 0., .5, .25])
    expected = np.full((len(q), len(values)), np.nan)
    for i, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if finite.size:
            expected[:, i] = np.quantile(finite, q)
    np.testing.assert_allclose(samples.quantile(q), expected, atol=1e-14)
    np.testing.assert_allclose(samples.quantile(.95), expected[1], atol=1e-14)
    assert samples.quantile([]).shape == (0, len(values))
    np.testing.assert_array_equal(values, before)


@pytest.mark.parametrize("invalid", [np.zeros(2), np.zeros((2, 3, 4)), np.array([["abc"]]),
                                     np.array([[1j]])])
def test_sample_matrix_must_be_real_and_two_dimensional(invalid):
    with pytest.raises(ValueError, match="points, replications"):
        cb.Samples(invalid)


def test_comparison_index_types_and_bounds():
    samples = cb.Samples(np.arange(9).reshape(3, 3))
    assert samples.compare(a=-1, b=np.int32(0)).difference == -6
    with pytest.raises(IndexError):
        samples.compare(a=3, b=0)
    for wrong in (True, 1.0, [0]):
        with pytest.raises(TypeError, match="integer"):
            samples.compare(a=0, b=wrong)


@pytest.mark.parametrize("dtype", [float, np.float32, np.int32, np.uint32, bool])
def test_full_numeric_rows_match_numpy(dtype):
    raw = np.array([[1, 1, 2, 8], [0, 1, 0, 2]], dtype=dtype)
    values = raw.astype(float)
    samples = cb.Samples(raw)
    np.testing.assert_allclose(samples.mean(), values.mean(axis=1))
    np.testing.assert_allclose(samples.std(), values.std(axis=1, ddof=1))
    np.testing.assert_allclose(samples.quantile([.1, .9]), np.quantile(values, [.1, .9], axis=1))
    assert samples.compare(a=0, b=1).difference == (values[1] - values[0]).mean()


def test_mean_with_only_dtype_uses_numpy_axis_and_nan_rules():
    samples = cb.Samples([[1, 3, np.nan], [3, 5, 7]])
    np.testing.assert_array_equal(samples.mean(), [2, 5])
    np.testing.assert_array_equal(samples.summary().mean, [2, 5])
    assert np.isnan(samples.mean(dtype=float))
    np.testing.assert_array_equal(samples.mean(axis=1, dtype=float), [np.nan, 5])


def test_numpy_reductions_keep_axes_dtypes_population_std_and_nan_behavior():
    data = np.array([[2., 4., 7.], [1., 5., np.nan]])
    samples = cb.Samples(data)
    np.testing.assert_array_equal(np.asarray(samples), data)
    np.testing.assert_array_equal(np.array(samples, copy=True), data)
    for reduction in (np.mean, np.std, np.nanmean, np.nanstd):
        for axis in (None, 0, 1, (0, 1)):
            np.testing.assert_array_equal(reduction(samples, axis=axis, keepdims=True),
                                          reduction(data, axis=axis, keepdims=True))
    for reduction in (np.mean, np.std):
        dest = np.empty(2, dtype=np.float32)
        assert reduction(samples, axis=1, where=np.isfinite(samples), dtype=np.float32,
                         out=dest) is dest
        np.testing.assert_allclose(dest, reduction(data, axis=1, where=np.isfinite(data)))
    np.testing.assert_array_equal(np.quantile(samples, [.25, .75], axis=1),
                                  np.quantile(data, [.25, .75], axis=1))
    np.testing.assert_array_equal(np.std(samples, axis=1, ddof=1), data.std(axis=1, ddof=1))
    np.testing.assert_array_equal(np.stack([samples, samples]), np.stack([data, data]))
    np.testing.assert_array_equal(samples + samples, data + data)
    assert np.isnan(np.mean(samples)) and np.isnan(np.std(samples))


def test_centering_prevents_loss_of_variance_at_large_offsets():
    raw = np.array([[1e12 + 1, 1e12 + 2, 1e12 + 3, np.nan]])
    assert cb.Samples(raw).std()[0] == 1


def test_real_failed_trials_are_omitted_from_counts_and_comparisons():
    class Reader(cb.Model):
        source: cb.Input[float]
        cost: cb.Output[float]

        @cb.process
        def read(self):
            self.cost = self.source.next()
            if self.cost < .5:
                self.cost = self.source.next()

    class Draw:
        def generate(self, rng, length):
            return rng.random(length)

    model = Reader()
    model.source = cb.sweep(cb.inputs.generated(Draw(), length=1, tag="a"),
                            cb.inputs.generated(Draw(), length=1, tag="b"))
    results = cb.Experiment(model, replications=80, seed=423).run(workers=2)
    costs = results[model].cost
    assert results.failed.any(axis=1).all()
    np.testing.assert_array_equal(costs.summary().count, (~results.failed).sum(axis=1))
    both = ~results.failed.any(axis=0)
    comparison = costs.compare(a=0, b=1)
    assert comparison.count == both.sum() > 1
    assert comparison.difference == pytest.approx((costs[1, both] - costs[0, both]).mean())
