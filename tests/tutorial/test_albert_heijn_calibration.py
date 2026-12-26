"""Reproduce the two calibration targets and check withheld comparisons."""

import csv
from pathlib import Path

import numpy as np
import pytest

from tutorial.albert_heijn_calibration import (
    COST, KM, MINUTES, RATES, baseline, calibrate, historical_cost, intervals,
    network, panels, samples,
)


def test_fit_does_not_read_held_out_targets(monkeypatch):
    # A missing E column and a missing third problem must leave the fit usable.
    import tutorial.albert_heijn_calibration as study

    for key in ("KM", "MINUTES", "COST"):
        restricted = np.full(COST.shape, np.nan)
        if key != "COST":
            restricted[:2, 3] = getattr(study, key)[:2, 3]
        monkeypatch.setattr(study, key, restricted)
    params = calibrate()
    assert params.scale == pytest.approx(0.808269, abs=1e-5)
    assert params.minutes_per_container == pytest.approx(4.52916, abs=1e-4)
    net = network(params.scale)
    totals = []
    for i, week in enumerate(panels()["persistent"][:2]):
        measures = baseline(net, intervals(samples(week, 800+i, True)))
        measures[1] += week.sum() / 100 * params.minutes_per_container
        totals.append(measures)
    assert sum(m[0] for m in totals) == pytest.approx(KM[:2, 3].sum(), rel=0.0001)
    assert sum(m[1] for m in totals) == pytest.approx(MINUTES[:2, 3].sum())


def test_calibrated_results_have_matching_targets():
    path = Path(__file__).resolve().parents[2] / "tutorial/albert_heijn_calibrated.csv"
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({(r["panel"], r["problem"], r["comparator"], r["policy"])
                             for r in rows}) == 24
    for row in rows:
        i = int(row["problem"]) - 1
        j = "ABCDE".index(row["comparator"])
        assert float(row["paper_cost"]) == COST[i, j]
        assert float(row["paper_minutes"]) == MINUTES[i, j]
        assert float(row["paper_km"]) == KM[i, j]
        estimate = historical_cost(float(row["km"]), float(row["minutes"]), RATES)
        assert estimate == pytest.approx(float(row["planned"]), abs=0.001)
        assert 100 * (estimate / COST[i, j] - 1) == pytest.approx(float(row["error_pct"]), abs=0.001)
