import numpy as np

from tutorial.policy_comparison import (
    FixedQuantity, MinMax, OrderUpTo, PeriodicReview, compare_policies, main,
)


def test_policies_are_compared_in_one_experiment():
    store, results = compare_policies(replications=6)
    policies = results.levels(store.policy)
    assert [type(p) for p in policies] == [OrderUpTo, MinMax, FixedQuantity, PeriodicReview]
    outcome = results[store]
    assert outcome.fill_rate.shape == (4, 6)
    orders = outcome.orders_per_week.mean()
    assert orders[0] > 5 * orders[1]            # daily review orders far more often
    assert abs(orders[3] - 1.0) < 0.05          # the weekly clock runs in its own point
    # Every policy sees the same demand stream (common random numbers).
    demand = [outcome.demand.rows(point, 0)[:10] for point in range(4)]
    assert all(np.array_equal(demand[0], other) for other in demand[1:])
    assert outcome.fill_rate.compare(a=0, b=1).count == 6


def test_policy_reports_with_and_without_intervals(capsys):
    main()
    assert capsys.readouterr().out.count("(SE ") == 3
    main(intervals=True)
    assert capsys.readouterr().out.count("(95% CI ") == 3
