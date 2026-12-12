import numpy as np
import pytest

import cimba as cb
from tutorial.forecasting import Warehouse, simulate


@pytest.mark.parametrize("batches, left_behind", [
    ([10, 10, 10, 10], [0, 0]),
    ([8, 8, 8, 16], [2, 0]),
])
def test_the_same_40_orders_can_miss_the_truck(batches, left_behind):
    warehouse = Warehouse()
    warehouse.orders = cb.inputs.trace(batches)
    warehouse.packing_time = cb.inputs.trace([4.0], on_exhausted="wrap")
    warehouse.extra_packer = cb.sweep(False, True)
    study = cb.Experiment(warehouse, window=cb.Window(duration=120))
    out = study.run(on_failure="raise")[warehouse]
    np.testing.assert_array_equal(out.unfinished[:, 0], left_behind)


def test_both_shifts_get_the_same_sampled_orders_and_packing_times():
    morning = simulate()
    assert morning.unfinished.shape == (2, 1_000)
    assert (morning.unfinished[1] <= morning.unfinished[0]).all()
    on_time = cb.Samples(morning.unfinished == 0)
    regular, extra = on_time.mean()
    assert regular < .95 < extra
    gain = on_time.compare(a=0, b=1)
    assert gain.count == 1_000
    assert gain.difference == pytest.approx((on_time[1] & ~on_time[0]).mean())
    assert not np.array_equal(morning.orders.prefix(0, 0), morning.orders.prefix(0, 1))

    for r in (0, 1, 3, 12, 52, 582):
        batches = morning.orders.prefix(0, r)
        minutes = morning.packing_time.prefix(0, r)
        assert batches.shape == (4,)
        assert np.all(batches >= 0)
        np.testing.assert_array_equal(batches, np.rint(batches))
        assert len(minutes) == batches.sum()
        np.testing.assert_array_equal(morning.orders.prefix(1, r), batches)
        np.testing.assert_array_equal(morning.packing_time.prefix(1, r), minutes)
