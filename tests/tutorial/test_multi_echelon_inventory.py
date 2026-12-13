import numpy as np

import cimba as cb
from tutorial.multi_echelon_inventory import (
    MultiEchelonInventory, SourceFacility, StockingFacility, bind_history,
)


def test_joint_demand_can_drive_heterogeneous_facilities():
    model = MultiEchelonInventory()
    assert type(model.facilities[0]) is SourceFacility
    assert all(type(node) is StockingFacility for node in model.facilities[1:])
    demand = np.tile(np.arange(1.0, 6.0), (8, 1))
    bind_history(model, demand, np.array([0.0]))
    results = cb.Experiment(
        model, window=cb.Window(duration=5), seed=123,
    ).run()
    assert not results.failed.any()
    assert results[model.facilities[0]].avg_on_hand[0, 0] == 0.0
    assert results[model.facilities[0]].service_level[0, 0] == 1.0
    assert all(results[node].service_level[0, 0] > 0
               for node in model.facilities[1:])
