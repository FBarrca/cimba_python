"""The scored horizon starts after seven prior dispatches."""
import numpy as np
import cimba as cb
from tutorial.renault.continuing import study
from tutorial.renault.data import INITIAL, N, PRIOR_PLAN, PRIOR_RELEASE, RELEASE, SHARE
from tutorial.renault.model import Network, WINDOW, opening_stock
from tutorial.renault.service import Design


def test_carry_over_and_no_double_counting():
    np.testing.assert_array_equal(opening_stock(0), INITIAL)
    assert PRIOR_RELEASE.sum() == 646
    assert PRIOR_PLAN[:7].sum() == 359
    prior = np.floor(SHARE * PRIOR_RELEASE).astype(int)
    for cover, depot in [(1, 217), (5, 117), (10, 52)]:
        stock = opening_stock(cover)
        assert stock[N] == depot
        assert stock.min() >= 0
        assert stock.sum() == prior.sum() - PRIOR_PLAN[1:7].sum() == 290
    model = Network()
    model.opening_cover = 5  # reconstructed-opening scenario
    model.closing.capture()
    results = cb.Experiment(model, window=WINDOW, seed=80).run()[model]
    served = results.requested.values.item() - results.substitutes.values.item()
    released = np.floor(SHARE * RELEASE).astype(int).sum()
    assert results.closing.trial(0, 0)[1][-1] == 290 + released - served


def test_default_opening_is_published_initial_inventory():
    assert Network().opening_cover == 0
    model = Network()
    model.closing.capture()
    results = cb.Experiment(model, window=WINDOW, seed=81).run()[model]
    served = results.requested.values.item() - results.substitutes.values.item()
    released = np.floor(SHARE * RELEASE).astype(int).sum()
    assert results.closing.trial(0, 0)[1][-1] == INITIAL.sum() + released - served


def test_inherited_stock_validation():
    policy, out = study()
    assert policy == Design(4, 3., 10, 150.)
    np.testing.assert_allclose(out.fill.mean(), [.827724, .955380, .961423, .960853, .963794],
                               atol=1e-6)
    assert out.fill.summary().confidence_interval()[0][2] > .95
    assert (out.fill.values[2] >= .95).sum() == 428
    assert np.all(out.requested.values == out.requested.values[0])
    assert np.all(out.fill.values <= out.fill_ceiling.values)
