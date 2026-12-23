import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial.dispatch_forecast import TRIPS, Rule, fit, simulate  # noqa: E402


def test_two_vans_leave_again_as_they_return():
    fitted = fit(TRIPS)
    days = simulate(fitted, TRIPS, record=True, replications=32)
    assert days.duration.source[0]["metadata"]["features"] == ("km", "stops", "departure")
    for r in range(32):
        errors = days.error.prefix(0, r)
        a, b = days.duration.requests(0, r)[:2]
        assert a.time == b.time == a.features[2] == b.features[2] == 0
        assert (a.features[0], b.features[0]) == (8, 10)
        time_a = round(a.values[0] + errors[0])
        time_b = round(b.values[0] + errors[1])
        early, late = sorted((time_a, time_b))
        planned = (time_a, time_b) if a.values[0] <= b.values[0] else (time_b, time_a)
        for rule, starts in zip(Rule, (planned, (late, early), (early, late))):
            calls = days.duration.requests(rule, r)
            assert len(calls) == 4 and calls[:2] == (a, b)
            np.testing.assert_array_equal(days.error.prefix(rule, r), errors)
            np.testing.assert_allclose([c.values[0] for c in calls],
                                       fitted.predict([c.features for c in calls]), rtol=1e-5)
            north, south = sorted(calls[2:], key=lambda c: -c.features[0])
            assert (north.features[0], south.features[0]) == (18, 8)
            assert (north.time, south.time) == (north.features[2], south.features[2]) == starts
            assert north.features[1] == days.north.prefix(0, r)[0]
            assert south.features[1] == days.south.prefix(0, r)[0]
            finish_n = north.time + round(north.values[0] + errors[2])
            finish_s = south.time + round(south.values[0] + errors[3])
            assert days.north_late[rule, r] == (finish_n > 100)
            assert days.south_late[rule, r] == (finish_s > 85)
            assert days.cost[rule, r] == (0.50 * (finish_n + finish_s)
                                         + 40 * (finish_n > 100) + 40 * (finish_s > 85))
    assert days.cost[:, 7].tolist() == [129, 129, 89]


def test_longest_trip_saves_money_at_the_expense_of_south():
    days = simulate(fit(TRIPS), TRIPS)
    assert days.cost.mean().argmin() == Rule.LONGEST_TRIP
    assert days.south_late.mean().argmin() == Rule.EARLIEST_DEADLINE
    saving = days.cost.compare(a=Rule.LONGEST_TRIP, b=Rule.FIXED)
    assert saving.confidence_interval()[0] > 0
