import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

import cimba as cb  # noqa: E402
from tutorial.rush_orders import (  # noqa: E402
    FEATURES, SLIP_MEAN, SLIP_SIGMA, THRESHOLDS, RepairShop, check, fit, job_log, risk_input, simulate,
)


@pytest.fixture(scope="module")
def trained():
    x, late = job_log()
    classifier = fit(x[:1000], late[:1000])
    return x, classifier, risk_input(classifier, record=True)


def test_native_classifier_matches_scikit_learn(trained):
    x, classifier, risk = trained
    assert check(risk, classifier, x[1000:]) < 1e-6


def test_refusals_leave_the_queue_and_service_times_belong_to_customers(trained):
    _, classifier, source = trained
    thresholds = (0.2, 0.3, 1.0)
    days = simulate(source, thresholds=thresholds, replications=32)
    assert days.risk.source[0]["metadata"]["features"] == FEATURES
    for r in range(32):
        arrivals = days.risk.requests(2, r)
        slip = days.slip.rows(2, r)
        for point, limit in enumerate(thresholds):
            calls = days.risk.requests(point, r)
            assert [(c.time, c.features[2]) for c in calls] == [
                (c.time, c.features[2]) for c in arrivals]
            risk = np.array([c.values[1] for c in calls])
            expected = classifier.predict_proba([c.features for c in calls])[:, 1]
            np.testing.assert_allclose(risk, expected, atol=1e-6)
            # Reconstruct the queue from the accepted jobs alone.
            queue = []
            finish = 0.0
            accepted = late = 0
            for job, call in enumerate(calls):
                queue = [(end, size) for end, size in queue if end > call.time]
                jobs, backlog, quote = call.features
                assert jobs == len(queue)
                assert backlog == pytest.approx(sum(size for _, size in queue))
                if limit < 1 and risk[job] >= limit:
                    continue
                finish = max(finish, call.time) + quote * slip[job]
                queue.append((finish, quote))
                accepted += 1
                late += finish - call.time > 180
            assert days.accepted[point, r] == accepted
            selected = risk if limit == 1 else risk[risk < limit]
            assert days.predicted_late[point, r] == pytest.approx(selected.sum())
            assert days.late[point, r] == late
            assert days.profit[point, r] == 30 * accepted - 100 * late
    assert days.profit[:, 18].tolist() == [300, 200, -650]


def test_replay_matches_until_another_threshold_changes_the_queue(trained):
    _, _, risk = trained
    day = simulate(risk, thresholds=(0.2,), replications=1)
    shop = RepairShop()
    shop.slip = cb.inputs.dist.lognormal(mean=SLIP_MEAN, sigma=SLIP_SIGMA, tag="slip")
    shop.risk = day.risk.realization(0, 0)
    shop.threshold = cb.sweep(0.2, 0.3)
    again = cb.Experiment(shop, replications=1, seed=12).run()
    assert again.meta.predictions.requests == 0
    assert again[shop].profit[0, 0] == day.profit[0, 0] == 240
    assert "replay mismatch at request 7" in again.failure_reasons[1, 0]


def test_leaving_room_for_later_jobs_beats_the_single_job_threshold(trained):
    _, classifier, _ = trained
    days = simulate(risk_input(classifier))
    assert THRESHOLDS[days.profit.mean().argmax()] == 0.2
    change = days.profit.compare(a=THRESHOLDS.index(0.3), b=THRESHOLDS.index(0.2))
    assert change.confidence_interval()[0] > 0
