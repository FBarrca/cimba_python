"""Contracts for the dated benchmark slice and its planning information."""
import numpy as np

from tutorial.renault import data as d


def test_anchor():
    assert d.DATES[0] == "2021-05-27" and d.DATES[-1] == "2021-06-16"
    assert d.PLAN.shape == (21, 35)
    assert d.LIMIT.shape == (21, 36)
    assert (d.PLAN.sum(axis=0) > 0).all()
    assert (d.PLAN.sum(), d.RELEASE.sum(), d.INITIAL.sum()) == (1286, 1471, 0)
    assert d.CODES[-1] == 90016100 and len(set(d.CODES)) == 36
    ordered = list(zip(d.KM[-1, :-1], d.CODES[:-1]))
    assert ordered == sorted(ordered)
    assert ordered[0] == (24, 7908422) and ordered[-1] == (187, 7908419)
    assert d.HOURS[-1].max() < d.DAILY_HOURS
    assert d.CAP == 154


def test_fit_uses_only_training_revisions():
    assert d.TRAIN[:, 3].sum() == 24011
    assert d.VALIDATION[:, 3].sum() == 23230
    x, lag, y = np.repeat(d.TRAIN[:, :3], d.TRAIN[:, 3], axis=0).T
    expected = np.linalg.lstsq(np.column_stack((x, lag)), y, rcond=None)[0]
    np.testing.assert_allclose([d.LEVEL, d.LAG], expected)
    scores = d.validation()
    np.testing.assert_allclose(scores["fitted"], [0.22525744, 1.12583037])
    np.testing.assert_allclose(scores["unchanged"], [0.19169178, 1.14890129])


def test_forecast_uses_only_current_residual_and_published_plan():
    history = d.PLAN.ravel().copy()
    history[0] += 1
    predicted = d.forecast(0, history)
    history[d.N:] = 9999
    np.testing.assert_array_equal(predicted, d.forecast(0, history))
    np.testing.assert_allclose(predicted[1, 1:], d.LEVEL * d.PLAN[1, 1:])
    history[2] += 1
    updated = d.forecast(0, history)
    np.testing.assert_allclose(updated[1, 2] - predicted[1, 2], d.LAG)
    assert np.all(updated >= 0)


def test_sampling_respects_bucket_edges_and_clips():
    for low, high in ((0, 0), (1, 4), (5, 9), (10, 100)):
        x, _, y, n = d.TRAIN.T
        mask = (x >= low) & (x <= high)
        errors = np.repeat((y - x)[mask], n[mask])
        day, i = np.argwhere((d.PLAN >= low) & (d.PLAN <= high))[0]
        base = d.PLAN[day, i]
        assert d.request(day, i, -100.) == max(0, base + errors.min())
        assert d.request(day, i, 100.) == max(0, base + errors.max())
