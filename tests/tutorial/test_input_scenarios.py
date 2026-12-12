"""Runnable migration and forecast examples."""

import numpy as np
import pytest

from cimba import inputs
from tutorial import input_scenarios as examples


def test_case_order_changes_outcomes_and_keeps_each_job_paired():
    out = examples.compare_orders()
    assert examples.job_correlation(out) > .99
    assert out.late.compare(a=0, b=1).count == 32
    assert np.any(out.late[0] != out.late[1])
    for rep in range(32):
        for record in (out.work, out.due):
            np.testing.assert_array_equal(record.prefix(0, rep), record.prefix(1, rep))
        work, due = out.work.prefix(0, rep), out.due.prefix(0, rep)
        for policy, step in enumerate((1, -1)):
            assert out.late[policy, rep] == (np.cumsum(work[::step]) > due[::step]).sum()


def test_source_and_fitted_examples():
    out = examples.compare_sources()
    np.testing.assert_array_equal(out.total[0], 98)
    assert out.total.shape == (4, 32)
    fitted = examples.fitted_examples()
    assert fitted.total.shape == (3, 32)
    for i in range(3):
        prefix = fitted.demand.prefix(i, 2)
        assert np.isfinite(prefix).all()
        assert sum(prefix) == fitted.total[i, 2]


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
