import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial import delivery_classifier as delivery, parcel_forecast as parcel  # noqa: E402


def test_forecast_precedes_the_error_and_only_unsorted_parcels_carry_over():
    model, errors = parcel.fit(parcel.HISTORY)
    weeks = parcel.simulate(model, errors, replications=16, record=True)
    for r in range(16):
        mornings = weeks.morning.prefix(0, r)
        draws = weeks.error.prefix(0, r)
        assert len(draws) == len(mornings) == 5
        assert np.isin(draws, errors).all()
        forecasts = model.predict(mornings[:, None])
        for point in range(2 * len(parcel.THRESHOLDS)):
            calls = weeks.forecast.requests(point, r)
            assert [c.time for c in calls] == [4, 28, 52, 76, 100]
            np.testing.assert_array_equal([c.features[0] for c in calls], mornings)
            np.testing.assert_allclose([c.values[0] for c in calls], forecasts, rtol=1e-6)
            np.testing.assert_array_equal(weeks.error.prefix(point, r), draws)
            threshold = parcel.THRESHOLDS[point // 2]
            bookings = backlog = nights = 0
            for forecast, error in zip(forecasts, draws):
                nights += backlog
                book = forecast + (backlog if point % 2 else 0) > threshold
                bookings += book
                backlog = max(0, backlog + round(forecast + error) - 140 - 40 * book)
            assert weeks.bookings[point, r] == bookings
            assert weeks.parcel_nights[point, r] == nights
            assert weeks.outsourced[point, r] == backlog
            assert weeks.cost[point, r] == 36 * bookings + 2 * nights + 4 * backlog
    # Thursday's five parcels change the Friday decision in the worked example.
    assert weeks.cost[4:6, 2].tolist() == [130, 82]


def test_delivery_outcomes_set_the_next_prediction_time():
    classifier = delivery.fit(delivery.HISTORY)
    routes = delivery.simulate(classifier, replications=16, record=True)
    for r in range(16):
        draws = routes.draw.prefix(0, r)
        travel = routes.travel.prefix(0, r)
        assert len(draws) == len(travel) == 12
        assert np.all((8 <= travel) & (travel <= 16))
        for i, departure in enumerate(delivery.DEPARTURES):
            np.testing.assert_array_equal(routes.draw.prefix(i, r), draws)
            np.testing.assert_array_equal(routes.travel.prefix(i, r), travel)
            calls = routes.risk.requests(i, r)
            probabilities = classifier.predict_proba([c.features for c in calls])
            np.testing.assert_allclose([c.values for c in calls], probabilities, atol=1e-6)
            missed = draws < probabilities[:, 1]
            service = np.where(missed, 2, 6)
            times = departure + np.cumsum(travel + service) - service
            np.testing.assert_allclose([c.time for c in calls], times)
            np.testing.assert_allclose([c.features[0] for c in calls], times)
            overtime = max(0, times[-1] + service[-1] - 300)
            assert routes.missed[i, r] == missed.sum()
            assert routes.overtime[i, r] == pytest.approx(overtime)
            assert routes.cost[i, r] == pytest.approx(12 * missed.sum() + overtime)


def test_using_mean_drive_times_hides_the_overtime_risk():
    classifier = delivery.fit(delivery.HISTORY)
    fixed = delivery.simulate(classifier, fixed=True)
    routes = delivery.simulate(classifier)
    i = delivery.DEPARTURES.index(80)
    assert not fixed.overtime.values[i].any()
    risk = (routes.overtime.values > 0).mean(axis=1)
    assert risk[i] > 0.05
    costs = routes.cost.mean()
    assert delivery.DEPARTURES[costs.argmin()] == 85
    assert delivery.DEPARTURES[np.where(risk <= 0.05, costs, np.inf).argmin()] == 75
