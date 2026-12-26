"""Check the policy selection boundary and the independent cost breakdown."""

import numpy as np

from tutorial import renault_search as search
from tutorial.renault import FLOWS
from tutorial.renault_stress import paired


def test_minimax_regret_and_tie_break(monkeypatch):
    replayed = []
    original = search.costs

    def track(scenario):
        replayed.append(scenario)
        return original(scenario)

    monkeypatch.setattr(search, "costs", track)
    ranking = search.tune()
    assert replayed == [0, 1]
    assert ranking[0] == ((4, 0), 27091, 76427, 2190)
    assert len({row[0] for row in ranking}) == len(ranking) == 49
    assert ranking == sorted(ranking, key=lambda row: (row[3], row[0]))
    best12 = min(row[1] for row in ranking)
    best13 = min(row[2] for row in ranking)
    for _, first, second, regret in ranking:
        assert regret == max(first - best12, second - best13)


def test_paired_daily_releases():
    planned = FLOWS[2, 0]
    assert planned[-1] == 0  # No delayed batch can move beyond the replay.
    replay = paired(0.25, 30, record=True)
    for trial in range(30):
        first = replay.arrivals.trial(0, trial)[1]
        second = replay.arrivals.trial(1, trial)[1]
        np.testing.assert_array_equal(first, second)
        pending = np.cumsum(planned - first)
        assert np.all((pending == 0) | (pending == planned))
    delayed = paired(1.0, 1, record=True)
    np.testing.assert_array_equal(delayed.arrivals.trial(0, 0)[1], np.roll(planned, 1))


def test_selected_rule_and_excess_by_supplier():
    from tutorial.renault import DATA, LIMIT, ledger

    replay = search.stress_test((4, 0))
    assert replay.trips.values.ravel().tolist() == [68, 49]
    assert replay.substitutes.values.ravel().tolist() == [158, 131]
    assert replay.freight.values.ravel().tolist() == [31058, 22326]
    assert replay.excess.values.ravel().tolist() == [7 * 2170, 20 * 2170]
    assert replay.cost.values.ravel().tolist() == [78006, 92057]
    np.testing.assert_array_equal(paired(0, 2).cost.mean(), replay.cost.mean())

    nights = []
    for days in (1, 4):
        _, closing = ledger(2, days)
        nights.append(np.maximum(0, closing - LIMIT[1:].T).sum(axis=0))
    extra = {site: n for site, n in zip(DATA["suppliers"], nights[1] - nights[0]) if n}
    assert extra == {"28610400": 9, "23989200": 4}
