import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import cimba as cb  # noqa: E402
from cimba import inputs  # noqa: E402
from tutorial.bottling import ORDERS_AVERAGE, simulate  # noqa: E402
from tutorial.bottling_forecast import (  # noqa: E402
    DESIGNS, TrustForecast, error, fit, forecasting_plant, hidden_demand, promotion_weeks,
    shifted, study)
from tutorial.bottling_policies import MostUrgent  # noqa: E402


def test_promotions_are_followed_by_a_dip_and_never_close_together():
    weeks = promotion_weeks(np.random.default_rng(1), 5000)
    promoted = np.flatnonzero(weeks[:, 1])
    assert np.diff(promoted).min() >= 5
    normal = np.setdiff1d(np.arange(4999), np.r_[promoted, promoted + 1])
    assert weeks[promoted, 0].mean() > 1.8 * weeks[normal, 0].mean()
    assert weeks[promoted[:-1] + 1, 0].mean() < 0.8 * weeks[normal, 0].mean()


def test_the_calendar_makes_the_forecast_more_accurate():
    assert error(fit()) < error(fit(calendar=False)) < error([None] * 5)


def test_each_midnight_supplies_the_features_the_model_was_trained_on():
    plant = forecasting_plant(MostUrgent(), fit())
    cola = plant.drinks[0]
    promo = np.zeros(20)
    promo[3] = 1                                   # days 21 to 27
    cola.trend, cola.promo = inputs.trace(np.ones(20)), inputs.trace(promo)
    cola.gap, cola.size = ORDERS_AVERAGE["gap"], ORDERS_AVERAGE["size"]
    cola.forecast = inputs.sklearn(fit()[0], record=True)
    requests = simulate(plant, 1)[cola].forecast.requests(0, 0)
    features = {round(call.time): call.features for call in requests}
    np.testing.assert_allclose([features[day][2] for day in (14, 15, 18, 21, 24, 28)],
                               np.array([0, 1, 4, 7, 4, 0]) / 7, atol=1e-6)
    np.testing.assert_allclose([features[day][3] for day in (21, 24, 28, 31, 35)],
                               np.array([0, 3, 7, 4, 0]) / 7, atol=1e-6)
    np.testing.assert_allclose([features[day][:2] for day in (20, 60)], 1.0, atol=0.03)


def test_without_trust_the_rule_is_most_urgent():
    costs = []
    for policy in (MostUrgent(), TrustForecast()):
        policy.start, policy.target = 5.0, 10.0
        policy.trust_next = policy.trust_length = 0.0
        plant = forecasting_plant(policy, fit())
        costs.append(simulate(plant, 20)[plant].cost.values)
    np.testing.assert_array_equal(*costs)


def test_forecasts_only_pay_with_the_right_trust():
    costs = {name: days.cost.values[0] for name, _, days in study(1500)}
    assert list(costs) == list(DESIGNS)

    def interval(name):
        change = cb.Samples(np.stack((costs["No forecast"], costs[name]))).compare(a=0, b=1)
        return change.confidence_interval(0.95)

    assert interval("Orders, full trust")[0] > 0
    assert interval("Calendar, full trust")[0] > 0
    assert interval("  run length only")[0] > 0
    assert interval("Calendar, tuned")[1] < 0
    assert interval("Known demand, tuned")[1] < interval("Calendar, tuned")[0]


def test_shipments_hide_lost_demand():
    (_, orders, _, real), (_, shipments, forecast, same) = hidden_demand()
    assert abs(orders) < 0.05 and shipments < orders - 0.05
    assert real == same and forecast < real - 0.05


def test_the_more_accurate_forecast_can_cost_more():
    low, high = shifted(fit(), -0.2), shifted(fit(), 0.2)
    assert error(low) < error(high)
    costs = []
    for models in (low, high):
        policy = TrustForecast()
        policy.start, policy.target, policy.trust_next, policy.trust_length = (
            DESIGNS["Calendar, full trust"][2])
        plant = forecasting_plant(policy, models)
        costs.append(simulate(plant, 300)[plant].cost.values[0])
    change = cb.Samples(np.stack(costs)).compare(a=0, b=1)
    assert change.confidence_interval(0.95)[1] < 0
