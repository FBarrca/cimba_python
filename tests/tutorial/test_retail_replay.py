import numpy as np
import pytest
from scipy.stats import nbinom

import cimba as cb

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import retail  # noqa: E402


def test_ledger_and_delayed_delivery():
    train, test = retail.history()
    assert (len(train), len(test)) == (104, 52)
    rows, wanted = retail.synthetic()
    ledger = np.concatenate((train, test))
    np.testing.assert_array_equal(rows, np.column_stack([ledger[k] for k in ledger.dtype.names]))
    np.testing.assert_array_equal(ledger["sold"], np.minimum(ledger["stock"], wanted))
    assert train[3]["due"] == 50 and train[4]["received"] == 50
    for name in ("received", "due", "left", "sold", "stock"):
        broken = ledger.copy()
        broken[name][4] += 1
        with pytest.raises(ValueError, match="week 5"):
            retail.audit(broken)


def test_censored_fit_and_uninformative_weeks():
    fit = retail.fit_mean
    assert fit([2, 4, 6], [8, 8, 8]) == pytest.approx(4.0)
    # When stock is zero the likelihood contribution is one for any mean.
    assert fit([2, 4, 6, 0], [8, 8, 8, 0]) == pytest.approx(4.0)
    assert fit([2, 4, 6], [8, 8, 6]) > 4
    with pytest.raises(ValueError):
        fit([2, 3], [2, 3])
    with pytest.raises(ValueError):
        fit([2, 4], [3, 3])


def test_protection_quantile_and_feasible_orders():
    train, _ = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    assert mean == pytest.approx(21.29, abs=.005)
    assert retail.protection_level(train["sold"].mean()) == 59
    level = retail.protection_level(mean)
    p = 4 / (4 + mean)
    cdf = .7 * nbinom.cdf([level - 1, level], 8, p) + .3 * nbinom.cdf([level - 1, level], 12, p)
    assert level == 76 and cdf[0] < .9 <= cdf[1]
    assert retail.order(50, 50, 100) == 0
    assert retail.order(45, 50, 100) == 6
    assert retail.order(15, 50, 100) == 8


def test_replay_preserves_sales_on_old_rule_and_pairs_reconstructions():
    train, test = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    retail.check_incumbent(test)
    rules = [retail.OLD, (50, 100)]
    trials = retail.replay(test, rules, retail.completions(test, mean), draws=12, capture=True)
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
    train, test = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    best, service = retail.tune(mean)
    assert (best, service) == ((50, 100), (70, 120))
    rules = [retail.OLD, best]
    capped = retail.replay(test, rules, cb.inputs.trace(test["sold"]))
    revealed = retail.check_year(train, test, rules)
    assert retail.saving(capped)[0] == -1090
    assert retail.saving(revealed)[0] == 274
    assert [revealed.sales.trial(i, 0)[1][3] for i in (0, 1)] == [46, 36]
    changed = test.copy()
    changed["sold"][0] -= 1
    with pytest.raises(ValueError, match="answer key"):
        retail.check_year(train, changed, rules)


def test_orders_cannot_see_demand_or_delivery_delay():
    _, test = retail.history()
    other = test.copy()
    other["lead"][0] = 2
    normal = retail.replay(test, [retail.OLD], cb.inputs.trace(test["sold"]), capture=True)
    shock = retail.replay(other, [retail.OLD], cb.inputs.trace(np.full(52, 50)), capture=True)
    assert normal.orders.trial(0, 0)[1][0] == shock.orders.trial(0, 0)[1][0] == 5


def test_fresh_years_share_the_same_hindsight_bound():
    years, bounds = retail.audit_years([retail.OLD, (50, 100), (45, 95), (70, 120)])
    assert years.cost.shape == (4, 64)
    regret = retail.annual_regret(years, bounds)
    assert np.all(regret.values >= 0)
    np.testing.assert_array_equal(regret.values + bounds, years.cost.values)
    with pytest.raises(ValueError, match="beat hindsight"):
        retail.annual_regret(years, years.cost.values.max(axis=0) + 1)
    assert years.cost.compare(a=1, b=0).confidence_interval()[0] > 0
    for source in (years.wanted, years.late):
        for i in range(1, 4):
            np.testing.assert_array_equal(source.prefix(0, 0), source.prefix(i, 0))


def test_capture_separates_on_hand_and_in_transit():
    train, _ = retail.history()
    start = retail.replay_orders(train[:5])
    np.testing.assert_array_equal(start.stock.trial(0, 0)[1], [60, 49, 16, 0, 50])
    np.testing.assert_array_equal(start.due.trial(0, 0)[1], [0, 0, 0, 50, 0])


def test_search_applies_an_integer_rule_and_validates_on_new_years():
    (trigger, target), result = retail.optimize(21.29, (50, 100), years=8,
                                               evaluations=30, validation=16)
    assert 30 <= trigger <= 100 and 10 <= target - trigger <= 70
    assert (trigger, target) == (int(trigger), int(target))
    assert result.estimate.n == 16 and result.estimate.mean > 0


def test_recorded_input_can_reproduce_one_year_with_captures():
    train, test = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    rules = [retail.OLD, (50, 100), (45, 95)]
    paths = retail.replay(test, rules, retail.completions(test, mean), draws=5)
    detail = retail.inspect_path(test, rules, paths, draw=3)
    np.testing.assert_array_equal(detail.sales.trial(0, 0)[1], test["sold"])
    np.testing.assert_array_equal(detail.cost.values[:, 0], paths.cost.values[:, 3])


def test_the_same_shop_replays_orders_and_can_replace_the_buyer():
    train, test = retail.history()
    recorded = retail.replay_orders(np.concatenate([train, test]))
    years = retail.replay(test, [retail.OLD, (50, 100)], cb.inputs.trace(test["sold"]),
                        capture=True)
    np.testing.assert_array_equal(years.stock.trial(0, 0)[1],
                                  recorded.stock.trial(0, 0)[1][retail.TRAIN:])
    assert years.stock.trial(0, 0)[1][1] == 52
    assert years.stock.trial(1, 0)[1][1] == 82


def test_repeated_replays_refit_each_ledger_and_keep_the_same_rules():
    rules = [retail.OLD, (50, 100)]
    scores = retail.repeat_replays(rules, histories=3, draws=16)
    assert scores.shape == (3, 3)
    for i, (capped, reconstructed, known) in enumerate(scores):
        data, wanted = retail.synthetic(seed=2027 + i)
        rows = np.rec.fromarrays(data.T, names=retail.FIELDS)
        train, test = rows[:retail.TRAIN], rows[retail.TRAIN:]
        mean = retail.fit_mean(train["sold"], train["stock"])
        inputs = retail.completions(test, mean)
        restored = retail.replay(test, rules, inputs, draws=16)
        assert reconstructed == pytest.approx(retail.saving(restored).mean())
        for requests, expected in [(test["sold"], capped), (wanted[retail.TRAIN:], known)]:
            run = retail.replay(test, rules, cb.inputs.trace(requests))
            assert retail.saving(run)[0] == expected


def test_replay_diagnostic_reports_the_minority_outcome(capsys):
    scores = np.array([[-10, 11, 12], [-5, -4, -2], [-3, 4, -1]])
    retail.report_replays(scores)
    report = capsys.readouterr().out
    assert "Proposed rule won 1/3" in report
    assert "Reconstructed: right sign 2/3" in report
    assert "identified 1 of 2 years" in report


def test_paired_search_comparison_uses_fresh_years_and_the_right_sign():
    train, _ = retail.history()
    mean = retail.fit_mean(train["sold"], train["stock"])
    rules = [retail.OLD, (50, 100), (45, 95)]
    for assumed in (mean, retail.TRUE_MEAN):
        fresh = retail.new_years(rules, assumed, 4096, seed=268)
        delta = fresh.cost.values[1] - fresh.cost.values[2]
        lo, hi = fresh.cost.compare(a=2, b=1).confidence_interval()
        assert retail.paired_savings(fresh, 2, 1).startswith(retail.euros(delta.mean(), 2))
        if assumed == mean:
            assert lo < 0 < hi
        else:
            assert 0 < lo < hi
