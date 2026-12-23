"""Numbers that the tutorial states without a script that prints them."""

import numpy as np
import pytest

import cimba as cb
from cimba import inputs
from tutorial.tut_5_1 import AssemblyLine


def test_three_faster_stations_make_the_line_stable():
    cycle = []
    for minutes in (5_000.0, 10_000.0, 20_000.0):
        line = AssemblyLine(duration=minutes)
        for station in (line.station_1, line.station_2, line.station_3):
            station.processing_time = inputs.dist.exponential(mean=2.5)
        results = cb.Experiment(line, replications=10, window=cb.Window(duration=minutes),
                                seed=45).run(on_failure="raise")
        cycle.append(results[line].avg_cycle_time.mean()[0])
    np.testing.assert_array_equal(np.round(cycle), [48, 46, 45])


def test_the_sorter_pays_from_147_parcels_on_an_empty_friday():
    pytest.importorskip("sklearn")
    from tutorial.parcel_forecast import HISTORY, fit

    _, errors = fit(HISTORY)

    def skip(forecast):
        return 4 * np.maximum(0, np.rint(forecast + errors) - 140).mean()

    assert round(skip(140)) == 20
    assert round(skip(145)) == 31
    assert skip(146) < 36 < skip(147)


def test_the_late_risk_means_what_it_says():
    pytest.importorskip("sklearn")
    from tutorial.rush_orders import calibration, fit, job_log

    rows, late = job_log()
    predicted, happened = calibration(fit(rows[:1000], late[:1000]))
    assert np.abs(predicted - happened).max() < 0.05
