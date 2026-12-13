import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import cimba as cb  # noqa: E402
from tutorial.rush_orders import (  # noqa: E402
    FEATURES, THRESHOLDS, RepairShop, check, fit, job_log, risk_input, simulate,
)


@pytest.fixture(scope="module")
def trained():
    x, late = job_log()
    classifier = fit(x[:1000], late[:1000])
    return x, classifier, risk_input(classifier, record=True)


def test_exported_classifier_matches_scikit_learn(trained):
    x, classifier, risk = trained
    assert check(risk, classifier, x[1000:]) < 1e-6


def test_each_arrival_uses_the_shop_state_and_the_threshold(trained):
    _, classifier, source = trained
    days = simulate(source, thresholds=(0.3, 1.0), replications=16)
    assert days.risk.source[0]["metadata"]["features"] == FEATURES
    for r in range(16):
        calls = days.risk.requests(0, r)
        assert calls == days.risk.requests(1, r)  # The threshold doesn't change the queue.
        assert [c.time for c in calls] == sorted(c.time for c in calls)
        assert all(c.operation == "predict_proba" and type(c.features[0]) is int for c in calls)
        risk = np.array([c.values[1] for c in calls])
        np.testing.assert_allclose([sum(c.values) for c in calls], 1, atol=1e-6)
        expected = classifier.predict_proba(np.array([c.features for c in calls]))[:, 1]
        np.testing.assert_allclose(risk, expected, atol=1e-6)
        assert days.accepted[0, r] == (risk < 0.3).sum()
        assert days.accepted[1, r] == len(calls)
        assert calls[0].features[:2] == (0, 0.0)


def test_a_recorded_day_replays_under_another_threshold(trained):
    _, _, risk = trained
    day = simulate(risk, thresholds=(0.3,), replications=1)
    shop = RepairShop()
    shop.risk = day.risk.realization(0, 0)
    shop.threshold = cb.sweep(0.3, 1.0)
    again = cb.Experiment(shop, replications=1, seed=12).run(on_failure="raise")
    assert again.meta.predictions.requests == 0
    assert again[shop].profit[0, 0] == day.profit[0, 0] == 180
    assert (again[shop].accepted[:, 0].tolist(), again[shop].profit[1, 0]) == ([6, 10], 200)
    other = cb.Experiment(shop, replications=1, seed=13).run()
    assert "replay mismatch at request 0" in other.failure_reasons[0, 0]


def test_break_even_threshold_beats_accepting_every_job(trained):
    _, classifier, _ = trained
    days = simulate(risk_input(classifier))
    best = int(np.argmax(days.profit.mean()))
    assert THRESHOLDS[best] in (0.3, 0.4)
    change = days.profit.compare(a=len(THRESHOLDS) - 1, b=THRESHOLDS.index(0.3))
    assert change.confidence_interval()[0] > 0
