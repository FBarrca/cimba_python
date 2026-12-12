"""Scalar queue handles use the engine's FIFO and priority queues."""

import cimba as cb


class Queues(cb.Model):
    fifo: cb.Store[float]
    ranked: cb.PriorityStore[int]
    first_fifo: cb.Output[float]
    first_ranked: cb.Output[int]

    @cb.process(priority=10)
    def producer(self):
        self.fifo.put(1.25)
        self.fifo.put(2.5)
        self.ranked.put(3, priority=1)
        self.ranked.put(7, priority=5)

    @cb.process
    def consumer(self):
        self.first_fifo = self.fifo.get()
        self.first_ranked = self.ranked.get()


def test_scalar_stores():
    queues = Queues()
    result = cb.Experiment(queues, replications=2).run(workers=1)
    assert result[queues].first_fifo.values.tolist() == [[1.25, 1.25]]
    assert result[queues].first_ranked.values.tolist() == [[7.0, 7.0]]


def test_direct_store_methods_resolve_each_scalar_type_and_priority():
    class Mixed(cb.Model):
        counts: cb.Store[int]
        prices: cb.Store[float]
        ranked_counts: cb.PriorityStore[int]
        ranked_prices: cb.PriorityStore[float]
        pending: cb.Output[int]
        total: cb.Output[float]

        @cb.process
        def use(self):
            self.counts.put(value=3)
            self.prices.put(value=1.5)
            self.ranked_counts.put(10)
            self.ranked_counts.put(value=100, priority=2)
            self.ranked_prices.put(2.5, 1)
            self.ranked_prices.put(1.0)
            self.pending = (self.counts.length() + self.prices.length()
                            + self.ranked_counts.length() + self.ranked_prices.length())
            self.total = (self.counts.get() * self.prices.get()
                          + self.ranked_counts.get() * self.ranked_prices.get())

    model = Mixed()
    result = cb.Experiment(model).run(on_failure="raise")[model]
    assert result.pending[0, 0] == 6
    assert result.total[0, 0] == 254.5
