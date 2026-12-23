import numpy as np
import pytest
from scipy.stats import nbinom

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import retail_history as history, retail_replay as case  # noqa: E402


def test_ledger_and_delayed_delivery():
    train, test = history.history()
    assert (len(train), len(test)) == (104, 52)
    rows, wanted = history.synthetic()
    ledger = np.concatenate((train, test))
    np.testing.assert_array_equal(rows, np.column_stack([ledger[k] for k in ledger.dtype.names]))
    np.testing.assert_array_equal(ledger["sold"], np.minimum(ledger["stock"], wanted))
    assert train[3]["due"] == 50 and train[4]["received"] == 50
    for name in ("received", "due", "left", "sold", "stock"):
        broken = ledger.copy()
        broken[name][4] += 1
        with pytest.raises(ValueError, match="week 5"):
            history.audit(broken)


def test_censored_fit_and_uninformative_weeks():
    fit = history.fit_mean
    assert fit([2, 4, 6], [8, 8, 8]) == pytest.approx(4.0)
    # When stock is zero the likelihood contribution is one for any mean.
    assert fit([2, 4, 6, 0], [8, 8, 8, 0]) == pytest.approx(4.0)
    assert fit([2, 4, 6], [8, 8, 6]) > 4
    with pytest.raises(ValueError):
        fit([2, 3], [2, 3])
    with pytest.raises(ValueError):
        fit([2, 4], [3, 3])


def test_protection_quantile_and_feasible_orders():
    train, _ = history.history()
    mean = history.fit_mean(train["sold"], train["stock"])
    assert mean == pytest.approx(21.29, abs=.005)
    assert case.protection_level(train["sold"].mean()) == 59
    level = case.protection_level(mean)
    p = 4 / (4 + mean)
    cdf = .7 * nbinom.cdf([level - 1, level], 8, p) + .3 * nbinom.cdf([level - 1, level], 12, p)
    assert level == 76 and cdf[0] < .9 <= cdf[1]
    assert history.order(50, 50, 100) == 0
    assert history.order(45, 50, 100) == 6
    assert history.order(15, 50, 100) == 8


def test_replay_preserves_sales_on_old_rule_and_pairs_reconstructions():
    train, test = history.history()
    mean = history.fit_mean(train["sold"], train["stock"])
    case.check_incumbent(test)
    rules = [history.OLD, (50, 100)]
    trials = case.replay(test, rules, case.completions(test, mean), draws=12, capture=True)
    for year in range(12):
        path = trials.wanted.prefix(0, year)
        np.testing.assert_array_equal(path, trials.wanted.prefix(1, year))
        np.testing.assert_array_equal(np.minimum(test["stock"], path), test["sold"])
        np.testing.assert_array_equal(trials.orders.trial(0, year)[1], test["cases"])
        np.testing.assert_array_equal(trials.sales.trial(0, year)[1], test["sold"])
        np.testing.assert_array_equal(trials.late.prefix(1, year), test["lead"] == 2)
        charge = (test["left"].sum() + 60 * sum(test["cases"] > 0)
                  + 9 * (path - test["sold"]).sum())
        assert trials.cost.values[0, year] == charge
    assert np.unique(trials.cost.values[0]).size > 1


def test_one_history_two_demand_assumptions():
    train, test = history.history()
    mean = history.fit_mean(train["sold"], train["stock"])
    best, service = case.tune(mean)
    assert (best, service) == ((50, 100), (70, 120))
    rules = [history.OLD, best]
    _, wanted = history.synthetic()
    capped = case.replay(test, rules, cb.inputs.trace(test["sold"]))
    revealed = case.replay(test, rules, cb.inputs.trace(wanted[104:]))
    assert case.saving(capped)[0] == -1090
    assert case.saving(revealed)[0] == 274


def test_orders_cannot_see_demand_or_delivery_delay():
    _, test = history.history()
    other = test.copy()
    other["lead"][0] = 2
    normal = case.replay(test, [history.OLD], cb.inputs.trace(test["sold"]), capture=True)
    shock = case.replay(other, [history.OLD], cb.inputs.trace(np.full(52, 50)), capture=True)
    assert normal.orders.trial(0, 0)[1][0] == shock.orders.trial(0, 0)[1][0] == 5


def test_fresh_years_share_the_same_hindsight_bound():
    years, bounds = case.audit_years([history.OLD, (50, 100), (70, 120)])
    assert years.cost.shape == (3, 64)
    assert np.all(years.cost.values >= bounds)
    assert years.cost.compare(a=1, b=0).confidence_interval()[0] > 0
    for source in (years.wanted, years.late):
        np.testing.assert_array_equal(source.prefix(0, 0), source.prefix(2, 0))


def test_capture_separates_on_hand_and_in_transit():
    train, _ = history.history()
    start = history.replay_orders(train[:5])
    np.testing.assert_array_equal(start.stock.trial(0, 0)[1], [60, 49, 16, 0, 50])
    np.testing.assert_array_equal(start.due.trial(0, 0)[1], [0, 0, 0, 50, 0])


def test_search_applies_an_integer_rule_and_validates_on_new_years():
    (trigger, target), result = case.optimize(21.29, (50, 100), years=8,
                                             evaluations=30, validation=16)
    assert 30 <= trigger <= 100 and 10 <= target - trigger <= 70
    assert (trigger, target) == (int(trigger), int(target))
    assert result.estimate.n == 16 and result.estimate.mean > 0


def test_recorded_input_can_reproduce_one_year_with_captures():
    train, test = history.history()
    mean = history.fit_mean(train["sold"], train["stock"])
    rules = [history.OLD, (50, 100), (45, 95)]
    paths = case.replay(test, rules, case.completions(test, mean), draws=5)
    detail = case.inspect_path(test, rules, paths, draw=3)
    np.testing.assert_array_equal(detail.sales.trial(0, 0)[1], test["sold"])
    np.testing.assert_array_equal(detail.cost.values[:, 0], paths.cost.values[:, 3])
