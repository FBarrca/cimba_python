import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyomo")
pytest.importorskip("highsbox")

from tutorial import wind_battery  # noqa: E402


def test_the_forecast_should_be_trusted_in_part():
    outcome = wind_battery.compare(0.0, 0.5, 1.0, replications=30)
    ignoring, tuned, trusting = outcome.cost.mean()
    assert tuned < 0.95 * trusting and tuned < ignoring
    assert outcome.short.mean()[1] < 1.0 < outcome.short.mean()[2]


def test_plans_are_unique():
    """The effect of theta is not an arbitrary choice among equal plans."""
    source = Path(wind_battery.__file__).read_text()
    first, last = (re.search(rf"    m\.{name} = pyo\.Var.*\n", source).group(0)
                   for name in ("buy", "short"))
    reordered = source.replace(last, "").replace(first, last + first)
    namespace = {"__name__": wind_battery.__name__}
    exec(compile(reordered, wind_battery.__file__, "exec"), namespace)
    np.testing.assert_allclose(namespace["compare"](0.5, 1.0, replications=10).cost.values,
                               wind_battery.compare(0.5, 1.0, replications=10).cost.values)


def test_tuning_finds_the_interior_optimum():
    system, best = wind_battery.tune(replications=15, validation=30, workers=2)
    assert 0.3 <= best[system.theta] <= 0.6
    assert best.estimate.n == 30
