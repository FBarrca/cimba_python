import numpy as np
import pytest

import cimba as cb
from tutorial.forecasting import HISTORY, Warehouse
from tutorial.rolling_forecast import (
    PerfectInformation, RollingWarehouse, compare, fit, forecast_input, simulate,
)


pytest.importorskip("skforecast")
pytest.importorskip("skl2onnx")
pytest.importorskip("onnxruntime")
pd = pytest.importorskip("pandas")


@pytest.fixture(scope="module")
def forecaster():
    return fit(HISTORY)


@pytest.fixture(scope="module")
def forecast(forecaster):
    return forecast_input(forecaster, record=True)


def test_native_forecasts_match_skforecast_at_each_cutoff(forecaster, forecast):
    fixed, updated, known = compare(forecast, replications=12)
    assert updated.forecast.source[0]["method"] == "onnx"
    for r in range(12):
        orders = updated.demand.prefix(0, r)
        for other in (fixed, known):
            np.testing.assert_array_equal(orders, other.demand.prefix(0, r))
        calls = updated.forecast.requests(0, r)
        assert len(calls) == 28
        history = pd.Series(np.r_[HISTORY[-1], orders])
        for day, call in enumerate(calls):
            assert call.time == day + 0.5
            window = history.iloc[day:day + 2]
            assert call.features == (window.iloc[1], window.iloc[0])
            expected = forecaster.predict(steps=1, last_window=window)
            np.testing.assert_allclose(call.values, expected, rtol=1e-6)
            # Stock is counted in whole cases. Check both forecasts lead
            # to the same decision even when close to an integer.
            assert np.ceil(call.values[0]) == np.ceil(expected.iloc[0])
    assert fixed.expedited[0, 0] == updated.expedited[0, 0] + 1
    np.testing.assert_allclose(fixed.cost[0, 0] - updated.cost[0, 0], 63)


def test_different_wednesdays_cannot_change_tuesdays_forecast(forecast):
    warehouse = RollingWarehouse()
    warehouse.forecast = forecast
    forecasts = []
    for wednesday in (18, 42):
        orders = cb.inputs.trace([32, 30, wednesday] + [0] * 25)
        updated = simulate(warehouse, orders, replications=1)
        fixed = simulate(Warehouse(), orders, replications=1)
        known = simulate(PerfectInformation(), orders, replications=1)
        forecasts.append(updated.forecast.prefix(0, 0))
        assert fixed.expedited[0, 0] == 1
        assert updated.expedited[0, 0] == 0
        assert known.expedited[0, 0] == int(wednesday > 38)
        assert updated.lost[0, 0] == max(0, wednesday - 38)
    np.testing.assert_array_equal(forecasts[0][:2], forecasts[1][:2])
    assert forecasts[0][2] != forecasts[1][2]


def test_forecast_saves_freight_at_the_expense_of_service(forecast, tmp_path):
    model = tmp_path / "orders.onnx"
    model.write_bytes(forecast.onnx_bytes)
    fixed, updated, known = compare(cb.inputs.onnx(model), replications=512)
    cost = cb.Samples(np.vstack((fixed.cost, updated.cost)))
    assert cost.compare(a=0, b=1).confidence_interval()[1] < 0
    assert updated.expedited.mean()[0] < fixed.expedited.mean()[0]
    assert (updated.lost > 0).mean() > (fixed.lost > 0).mean()
    np.testing.assert_array_equal(known.lost, fixed.lost)


def test_export_refuses_steps_the_graph_would_drop(forecaster):
    from skforecast.recursive import ForecasterRecursive
    from sklearn.linear_model import LinearRegression

    differenced = ForecasterRecursive(estimator=LinearRegression(), lags=2, differentiation=1)
    differenced.fit(y=pd.Series(HISTORY))
    with pytest.raises(ValueError, match="differentiation"):
        forecast_input(differenced)
    wider = ForecasterRecursive(estimator=LinearRegression(), lags=3)
    wider.fit(y=pd.Series(HISTORY))
    with pytest.raises(ValueError, match="expected features"):
        forecast_input(wider)
    assert forecast_input(forecaster).metadata == {"features": ("lag_1", "lag_2")}
