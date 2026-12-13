"""Check the same wheel in isolated core, sklearn and all installs."""

from importlib.metadata import metadata
from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np

import cimba as cb
from tutorial.rolling_forecast import HISTORY, WEEKS, RollingWarehouse, fit, forecast_input, simulate


def check(extra, graph):
    print(extra, cb.engine_version())
    extras = metadata("pycimba").get_all("Provides-Extra")
    assert "sklearn" in extras and {"onnx", "forecasting"}.isdisjoint(extras)
    packages = ("sklearn", "skforecast", "skl2onnx", "onnxmltools", "onnx", "onnxruntime")
    for package in packages:
        assert (find_spec(package) is not None) == (extra != "core"), package
    if extra != "all":
        assert find_spec("statsmodels") is None
    if extra == "core":
        return

    # Save the observations too, so different NumPy releases replay the same month.
    reference = graph.with_suffix(".npz")
    if extra == "sklearn":
        forecaster = fit(HISTORY)
        graph.write_bytes(forecast_input(forecaster).onnx_bytes)
        orders = np.random.default_rng(42).integers(10, 50, size=7 * WEEKS)
        rows = np.column_stack((orders, np.r_[HISTORY[-1], orders[:-1]]))
        np.savez(reference, orders=orders, predictions=forecaster.estimator.predict(rows))

    warehouse = RollingWarehouse()
    warehouse.forecast = cb.inputs.onnx(graph, record=True)
    with np.load(reference) as data:
        demand = cb.inputs.trace(data["orders"])
        month = simulate(warehouse, demand, replications=1)
        np.testing.assert_allclose(month.forecast.prefix(0, 0), data["predictions"], rtol=1e-6)
    warehouse.forecast = month.forecast.realization(0, 0)
    replay = simulate(warehouse, demand, replications=1)
    assert replay.forecast.requests(0, 0) == month.forecast.requests(0, 0)
    np.testing.assert_array_equal(replay.cost, month.cost)
    if extra == "all":
        # Loading the graph and replaying its predictions leave Python bindings unloaded.
        assert not set(packages).intersection(sys.modules)


if __name__ == "__main__":
    check(sys.argv[1], Path(sys.argv[2]))
