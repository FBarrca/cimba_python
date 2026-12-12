"""Tutorial 8: the 10:00 truck.

Can two packers get all the morning's orders onto the truck? We fit a
forecast to the warehouse's order history, then run a Monte Carlo experiment.
Each replication gives us a possible morning. We try it twice, once with
two packers and once with a third packer joining them at 09:00.
"""

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import cimba as cb


# Each row is a morning. Columns are orders released at 08:00, 08:30, 09:00 and 09:30.
HISTORY = np.array([
    [6,  8, 10,  9],
    [5,  8, 11, 12],
    [9, 10, 12,  8],
    [7,  7,  9, 10],
    [4,  9, 11, 14],
    [8,  8, 13,  9],
    [7, 11, 11, 11],
    [6, 10, 15, 12],
])


class OrderForecast:
    """Fit the daily pattern in batch sizes and sample one morning at a time."""

    def __init__(self, history):
        self.fitted = ExponentialSmoothing(
            np.ravel(history), seasonal="add", seasonal_periods=4,
        ).fit()
        self.errors = self.fitted.resid - self.fitted.resid.mean()

    def generate(self, rng, length):
        # statsmodels expects one column of errors per simulated path.
        errors = rng.choice(self.errors, size=(length, 1))
        orders = self.fitted.simulate(length, random_errors=errors)
        return np.maximum(0, np.rint(orders))


class Order(cb.Model):
    warehouse: cb.Ref["Warehouse"]
    minutes: float

    @cb.process
    def pack(self):
        self.warehouse.packers.acquire()  # wait until a packer is free
        cb.hold(self.minutes)
        self.warehouse.unfinished -= 1
        self.warehouse.packers.release()
        cb.release(self)


class Warehouse(cb.Model):
    orders: cb.Series[int] = cb.Series(step=30)
    packing_time: cb.Input[float] = cb.inputs.dist.uniform(low=3, high=7)
    packers: cb.Resource = cb.Resource(capacity=2)
    extra_packer: cb.Param[bool] = False
    unfinished: cb.Output[int] = 0

    @cb.process
    def receive_batches(self):
        for batch in range(4):
            if batch == 2 and self.extra_packer:  # 09:00
                self.packers.set_capacity(3)
            for _ in range(self.orders.now()):
                self.unfinished += 1
                # Assign the work when the order arrives, before it queues.
                cb.spawn(Order, warehouse=self, minutes=self.packing_time.next())
            cb.hold(30)


def simulate(history=HISTORY):
    forecast = OrderForecast(history)
    warehouse = Warehouse()
    warehouse.orders = cb.inputs.generated(forecast)
    warehouse.extra_packer = cb.sweep(False, True)
    # Stop when the truck leaves, even if some orders are still in progress.
    study = cb.Experiment(warehouse, window=cb.Window(duration=120),
                          replications=1_000, seed=42)
    return study.run(on_failure="raise")[warehouse]


if __name__ == "__main__":
    morning = simulate()
    on_time = cb.Samples(morning.unfinished == 0)
    regular, extra = on_time.mean()
    print("Mornings with every order packed by 10:00")
    print(f"Two packers throughout            {regular:.1%}")
    print(f"Third packer joins at 09:00       {extra:.1%}")
