"""Constrained policy selection, urgent dispatch and independent validation."""
import numpy as np
import pytest

from tutorial.renault.data import INITIAL, N, PLAN, RELEASE, SHARE
from tutorial.renault.policy import build
from tutorial.renault.service import Design, optimize, select, validate


def test_tomorrow_gets_stock_before_later_needs():
    stock = INITIAL.copy()
    stock[N] = 4
    expected = np.zeros_like(PLAN)
    expected[1, 4], expected[2, 2] = 4, 10
    np.testing.assert_array_equal(build(0, stock, expected, 5, 0., 400.), [[4, 4, -1, 0, -1, 0]])
    released = np.floor(SHARE * RELEASE).astype(int)
    deficit = PLAN.sum(axis=1).cumsum() - np.r_[0, released[:-1].cumsum()]
    assert deficit.max() == deficit[4] == 167


def test_service_search_and_fresh_validation():
    rows = optimize()
    assert len(rows) == 81 and sum(score.feasible for _, score in rows) == 36
    for _, score in rows:
        assert score.feasible == (score.constraints["fill"].estimate.mean >= .80)
    assert select(rows) == Design(4, 1., 10, 150.)
    designs, out = validate(rows)
    assert designs[1] == Design(4, 1., 10, 50.)
    np.testing.assert_allclose(out.fill.mean(), [.738623, .786739, .824091], atol=1e-6)
    np.testing.assert_allclose(out.total.mean(), [26959.75, 22986.13, 27017.02], atol=.01)
    assert out.fill.summary().confidence_interval()[0][2] > .80
    assert (out.fill.values[2] >= .80).sum() == 488
    assert np.all(out.fill.values <= out.fill_ceiling.values)
    assert out.fill_ceiling.mean()[0] == pytest.approx(.873221, abs=1e-6)


def test_no_design_meets_eighty_five_percent():
    rows = optimize(.85)
    assert select(rows) is None
    with pytest.raises(ValueError, match="No feasible"):
        validate(rows)
