import numpy as np
import pytest

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial.production_planning import compare, tune  # noqa: E402


def test_planning_for_more_than_the_forecast_pays():
    trusting, padded = compare(1.0, 1.24, replications=40).mean()
    assert padded < 0.75 * trusting


def test_tuning_finds_the_interior_optimum():
    factory, best = tune(replications=20, validation=60, workers=2)
    assert 1.1 <= best[factory.theta] <= 1.4
    assert best.estimate.n == 60 and np.isfinite(best.estimate.mean)
