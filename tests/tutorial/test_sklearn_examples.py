import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial import delivery_classifier as delivery, parcel_forecast as parcel  # noqa: E402


def test_forecast_precedes_the_afternoon_error():
    model, errors = parcel.fit(parcel.HISTORY)
    days = parcel.simulate(model, errors, replications=16, record=True)
    for r in range(16):
        morning, = days.morning.prefix(0, r)
        error, = days.error.prefix(0, r)
        assert error in errors
        expected, = model.predict([[morning]])
        for i, threshold in enumerate(parcel.THRESHOLDS):
            call, = days.forecast.requests(i, r)
            assert call.time == 4 and call.features == (morning,)
            np.testing.assert_allclose(call.values, [expected], rtol=1e-6)
            np.testing.assert_array_equal(days.error.prefix(i, r), [error])
            booked = expected > threshold
            overflow = max(0, round(expected + error) - (180 if booked else 140))
            assert days.booked[i, r] == booked
            assert days.overflow[i, r] == overflow
            assert days.cost[i, r] == 36 * booked + 4 * overflow


def test_delivery_outcomes_set_the_next_prediction_time():
    classifier = delivery.fit(delivery.HISTORY)
    routes = delivery.simulate(classifier, replications=16, record=True)
    for r in range(16):
        draws = routes.draw.prefix(0, r)
        assert len(draws) == 12
        for i, departure in enumerate(delivery.DEPARTURES):
            np.testing.assert_array_equal(routes.draw.prefix(i, r), draws)
            calls = routes.risk.requests(i, r)
            probabilities = classifier.predict_proba([c.features for c in calls])
            np.testing.assert_allclose([c.values for c in calls], probabilities, atol=1e-6)
            missed = draws < probabilities[:, 1]
            durations = np.where(missed, 14, 18)
            times = departure + 12 + np.cumsum(durations) - durations
            np.testing.assert_array_equal([c.time for c in calls], times)
            np.testing.assert_array_equal([c.features[0] for c in calls], times)
            overtime = max(0, departure + durations.sum() - 300)
            assert routes.missed[i, r] == missed.sum()
            assert routes.overtime[i, r] == overtime
            assert routes.cost[i, r] == 12 * missed.sum() + overtime
