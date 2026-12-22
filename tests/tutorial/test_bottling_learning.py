import numpy as np
import pytest

pytest.importorskip("sklearn")

from tutorial.bottling_learning import (  # noqa: E402
    BONUSES, LIFT, Marketing, beliefs, compare, effects, horizons, one_year, simulate, strength)


def test_the_familiar_campaign_is_known_and_the_new_ones_are_worse_on_average():
    drawn = np.array([effects(np.random.default_rng(seed), 4) for seed in range(2000)])
    assert (drawn[:, 0] == LIFT).all()
    assert 1.75 < drawn[:, 1:].mean() < 1.9
    assert (drawn[:, 1:].max(axis=1) > LIFT).mean() > 0.6


def test_the_year_in_the_chapter():
    tried, seen = one_year(6)
    np.testing.assert_array_equal(tried[:6], [1, 2, 3, 3, 3, 3])
    np.testing.assert_array_equal(seen[:6].round(2), [1.61, 0.73, 2.27, 1.98, 1.36, 4.21])
    history = beliefs(tried, seen)
    expected = [history[n + 1, 0, k] for n, k in enumerate(tried[:6])]
    score = [m + 0.5 * history[n + 1, 1, k] for n, (k, m) in enumerate(zip(tried, expected))]
    np.testing.assert_array_equal(np.round(expected, 2), [1.75, 1.50, 1.93, 1.94, 1.84, 2.20])
    np.testing.assert_array_equal(np.round(score, 2), [1.96, 1.71, 2.14, 2.13, 2.01, 2.36])


def test_the_model_chooses_by_the_beliefs_that_the_chapter_explains():
    for replication in (6, 14, 24):
        tried, seen = one_year(replication)
        history = beliefs(tried, seen)
        best = (history[:, 0] + 0.5 * history[:, 1]).argmax(axis=1)
        # Drinks that start in the same week choose before the first result is in.
        for n, campaign in enumerate(tried):
            assert campaign in best[max(0, n - 5):n + 1]


def test_the_best_guess_never_tries_anything_new():
    tried, _ = one_year(0, bonus=0.0)
    assert len(tried) > 20
    assert not tried.any()


def test_profit_counts_the_pallets_that_were_shipped():
    plant, results = simulate(Marketing(), replications=5)
    assert ((60_000 < results[plant].profit.values) & (results[plant].profit.values < 90_000)).all()


def test_extra_demand_is_worth_less_and_less():
    _, profit = strength(replications=100)
    gain = np.diff(profit)
    assert (gain > 0).all() and (np.diff(gain) < 0).all()


def test_trying_needs_time_to_pay_off():
    half = BONUSES.index(0.5)
    (quarter, quarter_ci), (year, year_ci) = horizons(13), horizons(52)
    assert round(quarter[half]) == -154 and quarter_ci[half][1] < 0
    assert round(year[half]) == 594 and year_ci[half][0] > 0
    assert year[-1] < year[half]


def test_the_bonus_beats_trying_everything():
    profit = dict(compare(1000))
    base = profit.pop("Familiar only")
    saving = {name: (values - base).mean() for name, values in profit.items()}
    assert saving["Known effects"] > saving["Bonus for doubt"] > saving["Try each once"] > 0
