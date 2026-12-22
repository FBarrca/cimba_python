import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial.bottling_forecast import fit, promotion_weeks  # noqa: E402
from tutorial.bottling_lookahead import rule  # noqa: E402
from tutorial.bottling_stress import (  # noqa: E402
    CONDITIONS, guarded, interval, score, simulate, stressed_weeks)
from tutorial.bottling_value import learn, learned  # noqa: E402


@pytest.fixture(scope="module")
def network():
    return next(iter(learn(rounds=0)))[1]


def costs(policy, title, replications=100):
    plant, results = simulate(policy, CONDITIONS[title], fit(), replications)
    return results[plant].cost.values[0]


def test_conditions_change_only_what_they_say():
    plain = promotion_weeks(np.random.default_rng(4), 30)
    stressed = stressed_weeks(3.0, 2)(np.random.default_rng(4), 30)
    np.testing.assert_allclose(stressed[:, 0], 3 * plain[:, 0])
    np.testing.assert_array_equal(stressed[2:, 1], plain[:-2, 1])


def test_the_rule_never_sees_the_forecast():
    expected = costs(rule("No forecast"), "As expected", 20)
    np.testing.assert_array_equal(expected, costs(rule("No forecast"), "Forecast stuck low", 20))


def test_the_guard_makes_a_stuck_forecast_harmless(network):
    base = costs(rule("No forecast"), "Forecast stuck low")
    low, high = (costs(guarded(network), f"Forecast stuck {level}") for level in ("low", "high"))
    np.testing.assert_array_equal(low, high)
    assert interval(base, low)[2] < 0
    assert interval(base, costs(learned(network), "Forecast stuck low"))[1] > 0


def test_scoring_with_the_model_prices_gives_the_simulated_cost():
    plant, results = simulate(rule("No forecast"), CONDITIONS["As expected"], fit(), 20)
    assert score(results[plant], 120, 800) == pytest.approx(results[plant].cost.mean()[0])
