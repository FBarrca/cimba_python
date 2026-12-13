"""Check the same wheel in isolated core, sklearn and all installs."""

from importlib.metadata import metadata
from importlib.util import find_spec
import sys

import numpy as np

import cimba as cb
from tutorial.rolling_forecast import HISTORY, WEEKS, RollingWarehouse, fit, forecast_input, simulate


def check(extra):
    print(extra, cb.engine_version())
    extras = metadata("pycimba").get_all("Provides-Extra")
    assert "sklearn" in extras and {"onnx", "forecasting"}.isdisjoint(extras)
    packages = ("sklearn", "skforecast", "skl2onnx", "onnxmltools", "onnx", "onnxruntime")
    assert not hasattr(cb.inputs, "onnx")
    assert not set(packages).intersection(sys.modules)
    for package in packages:
        assert (find_spec(package) is not None) == (extra != "core"), package
    if extra != "all":
        assert find_spec("statsmodels") is None
    if extra == "core":
        return

    forecaster = fit(HISTORY)
    orders = np.random.default_rng(42).integers(10, 50, size=7 * WEEKS)
    rows = np.column_stack((orders, np.r_[HISTORY[-1], orders[:-1]]))
    warehouse = RollingWarehouse()
    warehouse.forecast = forecast_input(forecaster, record=True)
    demand = cb.inputs.trace(orders)
    month = simulate(warehouse, demand, replications=1)
    assert month.forecast.source[0]["method"] == "sklearn"
    np.testing.assert_allclose(month.forecast.prefix(0, 0), forecaster.estimator.predict(rows), rtol=1e-6)
    warehouse.forecast = month.forecast.realization(0, 0)
    replay = simulate(warehouse, demand, replications=1)
    assert replay.forecast.requests(0, 0) == month.forecast.requests(0, 0)
    np.testing.assert_array_equal(replay.cost, month.cost)


if __name__ == "__main__":
    check(sys.argv[1])
