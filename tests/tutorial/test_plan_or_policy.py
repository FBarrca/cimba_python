"""The best fixed plan must lose to the rule by the amounts in chapter 12."""

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("statsmodels")

from tutorial import plan_or_policy  # noqa: E402
from tutorial.forecasting import tune_threshold  # noqa: E402


def test_no_plan_beats_the_policy(capsys):
    plan_or_policy.main()
    out = capsys.readouterr().out
    assert "Best plan (- - - Tue)                  1.00     49.6%   922.63" in out
    assert "Policy (stock below 40)                1.61     27.1%   852.58" in out
    assert "-70.04 euros (95% CI [-73.13, -66.96])" in out


def test_a_plan_expedites_on_its_own_days():
    months = plan_or_policy.every_plan(replications=50)
    pallets = [sum(plan // 3**week % 3 > 0 for week in range(4)) for plan in range(81)]
    np.testing.assert_array_equal(months.expedited.values, np.tile(pallets, (50, 1)).T)


def test_the_optimizer_finds_the_documented_threshold():
    threshold, cost = tune_threshold()
    assert threshold == 30
    assert cost.mean == pytest.approx(839.89, abs=0.01)
