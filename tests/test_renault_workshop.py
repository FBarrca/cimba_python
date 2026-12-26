"""The workshop log must add up to the simulation's own totals."""
import numpy as np
import pytest

import cimba as cb
from tutorial.renault import data as d
from tutorial.renault.model import Event, Network, WINDOW, opening_stock
from tutorial.renault.workshop import POLICIES, event_log, replay, run, save_csv


@pytest.mark.parametrize("name", list(POLICIES))
def test_log_reconciles_with_outputs(name):
    rows, out = run(POLICIES[name], seed=7)
    kind = rows[:, 1]
    value = lambda x: float(np.asarray(x).item())
    assert rows[kind == Event.SHORT, 5].sum() == pytest.approx(value(out.shortage))
    assert rows[kind == Event.SHORT, 4].sum() == value(out.substitutes)
    assert rows[kind == Event.DEPART, 5].sum() == pytest.approx(value(out.transport))
    assert (kind == Event.DEPART).sum() == value(out.trucks)
    assert rows[kind == Event.EXCESS, 5].sum() == pytest.approx(
        value(out.depot_excess) + value(out.supplier_excess))
    used = rows[kind == Event.USE, 4].sum()
    assert used + value(out.substitutes) == value(out.requested)
    # Every container a truck carries is unloaded, and stock never goes negative.
    assert rows[kind == Event.DEPART, 4].sum() == rows[kind == Event.UNLOAD, 4].sum()
    assert min(p[1].min() for p in replay(rows, opening_stock(0))) >= 0
    assert np.all(np.diff(rows[:, 0]) >= 0)


def test_replayed_stock_matches_the_nightly_count():
    model = Network()
    model.mode, model.buffer, model.horizon = 3, 3., 6
    model.log.capture()
    model.closing.capture()
    out = cb.Experiment(model, window=WINDOW, seed=7).run(workers=1, on_failure="raise")[model]
    rows = out.log.trial(0, 0)[1].reshape(-1, 6)
    path = replay(rows, opening_stock(0))
    times = np.array([p[0] for p in path])
    closing = out.closing.trial(0, 0)[1]
    for day in range(d.T):
        # At 22:00 every truck of the day has unloaded and later trucks hold nothing yet.
        stock = path[np.searchsorted(times, day + 22 / 24, side="right") - 1][1]
        assert stock.sum() == closing[day]


def test_plain_log_and_csv(tmp_path):
    rows, _ = run(POLICIES["React when short"], seed=7)
    entries = event_log(rows, days=range(2))
    assert {e["day"] for e in entries} == {"Thu 27 May", "Fri 28 May"}
    assert entries[0]["who"] == "Depot" and entries[0]["time"] == "06:00"
    assert sum(e["what"].startswith("on hand") for e in entries) == 2
    save_csv(entries, tmp_path / "week.csv")
    assert (tmp_path / "week.csv").read_text().startswith("day,time,who,what,containers,euros")
