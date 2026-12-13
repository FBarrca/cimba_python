import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial.dispatch_forecast import TRIPS, fit, simulate  # noqa: E402


def test_second_departure_depends_on_the_first_trip():
    fitted = fit(TRIPS)
    days = simulate(fitted, TRIPS, record=True, replications=32)
    for r in range(32):
        for point, distances in enumerate(((18, 8), (8, 18))):
            first, second = days.duration.requests(point, r)
            assert (first.features[0], second.features[0]) == distances
            assert first.time == first.features[2] == 0
            assert second.time == second.features[2]
            # Errors belong to routes even when we change their order.
            sampled = days.error.prefix(point, r)
            np.testing.assert_array_equal(sampled, days.error.prefix(0, r))
            stop = round(first.values[0] + sampled[point])
            finish = stop + round(second.values[0] + sampled[1 - point])
            assert second.time == stop
            assert days.cost[point, r] == 0.50 * finish + 40 * days.late[point, r]
            for request in (first, second):
                # The exported graph computes in float32.
                np.testing.assert_allclose(request.values[0],
                                           fitted.predict([request.features])[0], rtol=1e-5)
        a, b = [days.duration.requests(p, r) for p in (0, 1)]
        assert a[0].features[1] == b[1].features[1]
        assert a[1].features[1] == b[0].features[1]
    assert days.cost[:, 3].tolist() == [52.0, 88.5]
    assert days.duration.source[0]["metadata"]["features"] == ("km", "stops", "departure")


def test_north_first_reduces_late_returns_and_expected_cost():
    fitted = fit(TRIPS)
    days = simulate(fitted, TRIPS)
    assert days.late.mean()[0] < days.late.mean()[1]
    change = days.cost.compare(a=0, b=1)
    assert change.count == 10_000
    assert change.confidence_interval()[0] > 0
