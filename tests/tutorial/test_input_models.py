"""Input generator and migration recipes."""

import numpy as np
import pytest

from cimba import inputs
from tutorial import input_models as examples


def test_batch_preserves_paired_observations():
    jobs = np.array([[1, 4], [3, 10], [4, 12], [8, 24], [5, 14]])
    sampler = examples.JobSampler(jobs)
    batch = sampler.generate_batch([np.random.default_rng(s) for s in (1, 2)], 12)
    assert batch.shape == (2, 12, 2)
    assert all(list(row) in jobs.tolist() for row in batch.reshape(-1, 2))
    np.testing.assert_array_equal(batch[:1], sampler.generate_batch([np.random.default_rng(1)], 12))


def test_fitted_paths():
    t = np.arange(70)
    history = 15 + np.sin(2 * np.pi * t / 7) + np.random.default_rng(42).normal(size=len(t))
    for model in (examples.seasonal(history, 7, 7), examples.Autoregression(history)):
        path = model.generate(np.random.default_rng(1), 7)
        assert path.shape == (7,)
        assert np.isfinite(path).all()


HISTORY = np.array([0, 0, 1, 0, 5, 2, 0, 9.0])


@pytest.mark.parametrize("generator", [
    examples.Blocks(HISTORY, 3), examples.Blocks(HISTORY, 3, circular=True),
    examples.Intermittent(HISTORY),
    examples.Wild(np.ones(8), HISTORY - 1),
    examples.Forecast(np.ones(8), HISTORY - 1),
])
def test_resampling_recipes_are_seeded_and_stable(generator):
    source = inputs.generated(generator, length=8)
    short, long = [source.generate([inputs.trace_rng(11, "demand")], n)[0] for n in (4, 8)]
    np.testing.assert_array_equal(short, long[:4])
    if isinstance(generator, examples.Wild):
        np.testing.assert_array_equal(np.abs(long - 1), np.abs(HISTORY - 1))
    else:
        assert np.isin(long, HISTORY).all()


def test_external_bootstraps_match_legacy_draws_and_preserve_prefixes():
    from tutorial.multi_echelon_inventory import stationary

    panel = np.column_stack((HISTORY, HISTORY + 10))
    # Captured from the previous helpers with seed 11 and mean block length 3.
    tag = "joint:97bc634c9a4e2faefd9ff86d2190ceaf843d95897f4281cc37b0a32bf0a3f94d"
    iid = [0, 0, 5, 9, 1, 2, 1, 2, 0, 1, 9, 0, 0, 1, 0, 2, 1, 0, 0, 1, 1, 0, 0]
    blocks = [0, 0, 1, 0, 5, 2, 0, 5, 2, 1, 0, 2, 0, 0, 1, 0, 5, 1, 0, 5, 2, 0, 5]
    joint = np.array([0, 5, 2, 0, 0, 9, 0, 0, 1, 0, 5, 2, 0, 1, 0, 0, 0, 0, 1, 0, 5, 2, 0])
    paths = inputs.generated(stationary(panel, 3), columns=("a", "b"), tag=tag)
    for source, expected in (
        (inputs.generated(lambda rng, n: rng.choice(HISTORY, size=n)), iid),
        (inputs.generated(stationary(HISTORY, 3)), blocks),
        (paths["a"], joint),
        (paths["b"], joint + 10),
    ):
        for n in (5, 23):
            actual = source.generate([inputs.trace_rng(11, source.tag or "demand")], n)[0]
            np.testing.assert_array_equal(actual, expected[:n])
