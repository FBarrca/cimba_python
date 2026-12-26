"""Audit the information passed to the Renault revision model."""

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("skl2onnx")

from tutorial.renault import DATA, DATES, FLOWS, LIMIT, N  # noqa: E402
from tutorial.renault_forecast import compare, fit, simulate  # noqa: E402


def test_native_forecast_uses_only_the_previous_plan():
    prior, revised, withheld = FLOWS[:, 1:, 1:].reshape(3, -1)
    fitted = fit()
    assert fitted.coef_[0] == pytest.approx((prior @ revised) / (prior @ prior))
    results = simulate(fitted, record=True)
    calls = results.revision.requests(2, 0)
    assert len(calls) == 630
    assert all(call.time == 0 for call in calls)
    np.testing.assert_array_equal([call.features for call in calls], revised[:, None])
    predictions = fitted.predict(revised[:, None])
    np.testing.assert_allclose([call.values[0] for call in calls], predictions, rtol=1e-5)
    for i, plan in enumerate((prior, revised, np.rint(predictions))):
        assert results.mae[i, 0] == pytest.approx(np.abs(plan - withheld).mean())

    np.testing.assert_array_equal(np.rint(predictions), revised)
    np.testing.assert_array_equal(results.deliveries.trial(1, 0)[1],
                                  results.deliveries.trial(2, 0)[1])
    loads = results.deliveries.trial(0, 0)[1].reshape(-1, N - 1)
    closing = results.closing.trial(0, 0)[1].reshape(-1, N - 1)
    supplier = DATA["suppliers"].index("7908422")
    assert loads[DATES.index("25/07/2021"), supplier] == 3
    nights = np.maximum(0, closing - LIMIT[1:].T).sum(axis=0)
    assert nights[supplier] == 7
    assert nights[DATA["suppliers"].index("23989200")] == 4
    assert nights.sum() == 11


@pytest.mark.parametrize("rollout, costs, substitutes", [
    (False, [75076, 51600, 51600], [144, 138, 138]),
    (True, [112759, 47550, 47550], [132, 134, 134]),
])
def test_forecast_policy_interaction(rollout, costs, substitutes):
    rows = compare(rollout=rollout)
    assert [row["cost"] for row in rows] == costs
    assert [row["substitutes"] for row in rows] == substitutes
    assert [row["mae"] for row in rows] == pytest.approx([105 / 630, 93 / 630, 93 / 630])
